"""Task 16.2: the Knowledge Retrieval Agent (FR-13).

Owner: Developer B.

Flow of :meth:`KnowledgeRetrievalAgent.run`:

1. :func:`~buildsage.agents.knowledge_retrieval.queries.plan_queries` builds guide and incident
   queries with the category filter (one pair per candidate for an ambiguous job). An
   unsupported or unclassified job is not searched at all (OD-18 recommendation (b), pending).
2. The queries run against the injected ``Retriever``. **Any** ``error`` response makes the output
   ``failed`` with that error (FR-13.6). Knowledge is never reported from a partial search that the
   agent cannot vouch for.
3. The results become ranked ``KnowledgeItem``s. Each one gets a deterministic finding scoped as
   "document X states ..." with status ``confirmed_observation`` and an excerpt copied from the
   chunk (FR-13.7). Guides and incident records stay distinguishable (FR-13.3).
4. No relevant result gives ``ok`` with a "no relevant knowledge found" finding and no reference at
   all (FR-13.5). The LLM is not called, so it cannot fill the gap from memory.
5. The LLM groups the items by cause and points out conflicts. A deterministic guard accepts only
   evidence ids that were shown to the model, accepts stated causes, fixes and verifications only
   when they occur in the excerpt, and keeps a group's cause only when one of its excerpts states
   it. Every pair of distinct cause groups is reported as a conflict: different causes for the same
   failure are flagged, never resolved (FR-13.4).
6. An LLM failure gives ``degraded`` with the ungrouped items and their findings.

``run`` never raises. ``run_with_evidence`` also returns the evidence items of the knowledge items,
which the orchestrator registers before validation. Log text reaches the model only inside framed
data blocks (FR-13.8).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib import resources
from itertools import combinations
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from buildsage.agents.knowledge_retrieval.queries import (
    CollectedKnowledge,
    KnowledgeQueryConfig,
    QueryOutcome,
    collect_results,
    plan_queries,
    run_queries,
)
from buildsage.common.errors import BuildSageError
from buildsage.common.prompting import EvidenceBlock, FramedPrompt, PromptFramer
from buildsage.common.redaction import Redactor
from buildsage.contracts.agents import (
    AgentInput,
    AgentOutput,
    KnowledgeRetrievalInput,
    KnowledgeRetrievalOutput,
)
from buildsage.contracts.enums import (
    AgentStatus,
    CitationRole,
    ClassificationOutcome,
    EpistemicStatus,
    RetrievalStatus,
    SourceType,
)
from buildsage.contracts.evidence import Citation, EvidenceItem
from buildsage.contracts.findings import (
    CauseGroup,
    InvestigationFinding,
    KnowledgeConflict,
    KnowledgeItem,
)
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.protocols import LLMClient
from buildsage.contracts.retrieval import Retriever

logger = logging.getLogger(__name__)

AGENT_NAME: Final = "knowledge_retrieval"
PROMPT_VERSION: Final = "knowledge_retrieval/v1"
CONTEXT_BLOCK_ID: Final = "job_context"
MAX_GROUPS: Final = 10
MAX_CONFLICTS: Final = 20
MAX_CAUSE_CHARS: Final = 2000
MAX_REASON_CHARS: Final = 500
MAX_EXCERPT_CHARS: Final = 200
MAX_STATEMENT_CHARS: Final = 1000

DOCUMENT_SCOPE_NOTE: Final = (
    "This states what the document says. It is not a confirmed fact about this failure."
)
NO_KNOWLEDGE_STATEMENT: Final = (
    "No relevant troubleshooting knowledge or past incident was found for this failure."
)
NO_QUERY_STATEMENT: Final = (
    "No knowledge search was made because no log fact or log finding was available to search for."
)

_CONTROL: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


# ------------------------------------------------------------------------------- draft schema
class DraftItemFields(BaseModel):
    """What the model says one excerpt states. Checked against the excerpt by the guard."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str
    stated_cause: str | None = None
    stated_fix: str | None = None
    stated_verification: str | None = None


class DraftCauseGroup(BaseModel):
    """A cause and the excerpts the model says state it."""

    model_config = ConfigDict(extra="ignore")

    cause: str
    evidence_ids: list[str] = Field(default_factory=list)


class DraftConflict(BaseModel):
    """Two groups (1-based positions in ``cause_groups``) that disagree."""

    model_config = ConfigDict(extra="ignore")

    group_a: int
    group_b: int
    reason: str = ""


class KnowledgeDraft(BaseModel):
    """The structure the LLM must fill. The guard turns it into contract values."""

    model_config = ConfigDict(extra="ignore")

    items: list[DraftItemFields] = Field(default_factory=list)
    cause_groups: list[DraftCauseGroup] = Field(default_factory=list)
    conflicts: list[DraftConflict] = Field(default_factory=list)


# ------------------------------------------------------------------------------------ helpers
def load_prompt(version: str = "v1") -> str:
    """Read a versioned system prompt from the package data."""
    resource = resources.files("buildsage.agents.knowledge_retrieval").joinpath(
        "prompts", f"{version}.md"
    )
    return resource.read_text(encoding="utf-8")


def _normalize(text: str) -> str:
    return " ".join(_CONTROL.sub(" ", text).split())


def _clean(text: str, limit: int, redactor: Redactor) -> str:
    return redactor.redact_text(_normalize(text))[:limit].strip()


def _occurs_in(value: str, excerpt: str) -> bool:
    """Whether ``value`` occurs in ``excerpt``, ignoring whitespace and case."""
    needle = _normalize(value).casefold()
    return bool(needle) and needle in _normalize(excerpt).casefold()


def excerpt_of(content: str, limit: int = MAX_EXCERPT_CHARS) -> str | None:
    """A short excerpt that is an exact slice of ``content``: its start, cut at a word boundary."""
    start = len(content) - len(content.lstrip())
    end = min(len(content), start + limit)
    if end < len(content):
        space = content.rfind(" ", start, end)
        if space > start + limit // 2:
            end = space
    piece = content[start:end].rstrip()
    return piece or None


def _doc_kind(item: KnowledgeItem) -> str:
    return "incident record" if item.doc_type == "incident" else "troubleshooting document"


def knowledge_claim_id(kind: str, job_id: int, number: int | None = None) -> str:
    """A finding ID unique across the jobs of one run.

    Numbered kinds give ``knowledge.<kind>.<job_id>.<n>`` (``knowledge.doc.2002.1``); fixed kinds
    give ``knowledge.<kind>.<job_id>`` (``knowledge.none_found.2002``).
    """
    base = f"knowledge.{kind}.{job_id}"
    return base if number is None else f"{base}.{number}"


def document_finding(
    item: KnowledgeItem, number: int, job_id: int, redactor: Redactor
) -> InvestigationFinding | None:
    """The deterministic "document X states ..." finding of one item (FR-13.7)."""
    excerpt = excerpt_of(item.excerpt)
    if excerpt is None:
        return None
    where = f", section '{_clean(item.section, 200, redactor)}'" if item.section else ""
    quoted = _clean(excerpt, MAX_EXCERPT_CHARS, redactor)
    statement = f'The {_doc_kind(item)} {item.doc_id}{where} states: "{quoted}"'
    return InvestigationFinding(
        finding_id=knowledge_claim_id("doc", job_id, number),
        job_id=job_id,
        source=SourceType.KNOWLEDGE,
        statement=statement[:MAX_STATEMENT_CHARS],
        status=EpistemicStatus.CONFIRMED_OBSERVATION,
        citations=(
            Citation(
                evidence_id=item.evidence_id,
                role=CitationRole.SUPPORTS,
                observed_excerpt=excerpt[:4000],
            ),
        ),
        limitations=(DOCUMENT_SCOPE_NOTE,),
        produced_by=AGENT_NAME,
    )


def process_finding(kind: str, job_id: int, statement: str) -> InvestigationFinding:
    """A finding about the search itself. It cites nothing, so it is never presented as fact.

    Its ID is ``knowledge.<kind>.<job_id>``, for example ``knowledge.not_searched.2002``.
    """
    return InvestigationFinding(
        finding_id=knowledge_claim_id(kind, job_id),
        job_id=job_id,
        source=SourceType.KNOWLEDGE,
        statement=statement,
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY,
        limitations=(
            "This describes the knowledge search. Missing knowledge does not show that the "
            "failure is new or unknown.",
        ),
        produced_by=AGENT_NAME,
    )


# ------------------------------------------------------------------------------------- guard
@dataclass(slots=True)
class GuardResult:
    """The checked grouping, the enriched items and what the guard removed."""

    items: tuple[KnowledgeItem, ...]
    cause_groups: tuple[CauseGroup, ...]
    conflicts: tuple[KnowledgeConflict, ...]
    notes: list[str] = field(default_factory=list)


def guard_draft(
    draft: KnowledgeDraft,
    items: Sequence[KnowledgeItem],
    shown_ids: Sequence[str],
    redactor: Redactor | None = None,
) -> GuardResult:
    """Turn an LLM draft into grounded cause groups and conflicts. Deterministic and total.

    Args:
        draft: What the model returned.
        items: The retrieved items (the only knowledge that exists).
        shown_ids: Evidence ids that were in the prompt. Others are ignored.
        redactor: Cleans free text.
    """
    red = redactor if redactor is not None else Redactor()
    shown = set(shown_ids)
    by_id = {i.evidence_id: i for i in items if i.evidence_id in shown}
    ignored_ids = 0
    ungrounded_fields = 0

    enriched = {i.evidence_id: i for i in items}
    for entry in draft.items:
        item = by_id.get(entry.evidence_id)
        if item is None:
            ignored_ids += 1
            continue
        updates: dict[str, str] = {}
        for name in ("stated_cause", "stated_fix", "stated_verification"):
            value = getattr(entry, name)
            if not value or getattr(item, name) is not None:
                continue
            if _occurs_in(value, item.excerpt):
                updates[name] = _clean(value, MAX_CAUSE_CHARS, red)
            else:
                ungrounded_fields += 1
        if updates:
            enriched[item.evidence_id] = enriched[item.evidence_id].model_copy(update=updates)

    groups: list[CauseGroup] = []
    position_to_group: dict[int, str] = {}
    grouped: set[str] = set()
    dropped_groups = 0
    for position, draft_group in enumerate(draft.cause_groups[:MAX_GROUPS], start=1):
        member_ids: list[str] = []
        for evidence_id in draft_group.evidence_ids:
            if evidence_id not in by_id:
                ignored_ids += 1
            elif evidence_id not in grouped and evidence_id not in member_ids:
                member_ids.append(evidence_id)
        if not member_ids:
            dropped_groups += 1
            continue
        members = [enriched[i] for i in member_ids]
        cause = _grounded_cause(draft_group.cause, members, red)
        if cause is None:
            dropped_groups += 1
            continue
        group_id = f"kg.{len(groups) + 1}"
        groups.append(
            CauseGroup(group_id=group_id, cause=cause, item_evidence_ids=tuple(member_ids))
        )
        position_to_group[position] = group_id
        grouped.update(member_ids)
    if len(draft.cause_groups) > MAX_GROUPS:
        dropped_groups += len(draft.cause_groups) - MAX_GROUPS

    conflicts = _conflicts(draft.conflicts, groups, position_to_group, red)
    notes: list[str] = []
    for count, message in (
        (ignored_ids, "evidence id(s) that were not shown to the model were ignored"),
        (ungrounded_fields, "stated cause, fix or verification value(s) not found in the excerpt"),
        (dropped_groups, "cause group(s) dropped: no valid excerpt, or a cause no excerpt states"),
    ):
        if count:
            notes.append(f"Guard: {count} {message}.")
    ordered = tuple(enriched[i.evidence_id] for i in items)
    return GuardResult(ordered, tuple(groups), conflicts, notes)


def _grounded_cause(
    proposed: str, members: Sequence[KnowledgeItem], redactor: Redactor
) -> str | None:
    """The group's cause: the model's text if an excerpt states it, else a member's stated cause."""
    if proposed and any(_occurs_in(proposed, m.excerpt) for m in members):
        return _clean(proposed, MAX_CAUSE_CHARS, redactor) or None
    for member in members:
        if member.stated_cause:
            return _clean(member.stated_cause, MAX_CAUSE_CHARS, redactor) or None
    return None


def _conflicts(
    drafts: Sequence[DraftConflict],
    groups: Sequence[CauseGroup],
    position_to_group: dict[int, str],
    redactor: Redactor,
) -> tuple[KnowledgeConflict, ...]:
    """Every pair of distinct cause groups conflicts. The model only supplies the wording."""
    reasons: dict[frozenset[str], str] = {}
    for draft in drafts:
        a, b = position_to_group.get(draft.group_a), position_to_group.get(draft.group_b)
        if a is None or b is None or a == b:
            continue
        reason = _clean(draft.reason, MAX_REASON_CHARS, redactor)
        if reason:
            reasons.setdefault(frozenset((a, b)), reason)
    conflicts: list[KnowledgeConflict] = []
    for first, second in combinations(groups, 2):
        if len(conflicts) >= MAX_CONFLICTS:
            break
        key = frozenset((first.group_id, second.group_id))
        reason = reasons.get(key) or (
            "The retrieved documents state different causes for this failure: "
            f"'{first.cause[:200]}' and '{second.cause[:200]}'."
        )
        conflicts.append(
            KnowledgeConflict(group_ids=(first.group_id, second.group_id), reason=reason)
        )
    return tuple(conflicts)


def conflict_findings(
    conflicts: Sequence[KnowledgeConflict],
    groups: Sequence[CauseGroup],
    items: Sequence[KnowledgeItem],
    job_id: int,
) -> tuple[InvestigationFinding, ...]:
    """One finding per conflict. Both sides are cited; neither is chosen."""
    by_group = {g.group_id: g for g in groups}
    doc_of = {i.evidence_id: i.doc_id for i in items}
    findings: list[InvestigationFinding] = []
    for number, conflict in enumerate(conflicts, start=1):
        sides = [by_group[g] for g in conflict.group_ids]
        docs = [", ".join(sorted({doc_of[e] for e in s.item_evidence_ids})) for s in sides]
        statement = (
            f"Retrieved knowledge disagrees about the cause. {docs[0]} state(s) one cause and "
            f"{docs[1]} state(s) another. Both are kept. {conflict.reason}"
        )
        findings.append(
            InvestigationFinding(
                finding_id=knowledge_claim_id("conflict", job_id, number),
                job_id=job_id,
                source=SourceType.KNOWLEDGE,
                statement=statement[:MAX_STATEMENT_CHARS],
                status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
                citations=tuple(
                    Citation(evidence_id=s.item_evidence_ids[0], role=CitationRole.SUPPORTS)
                    for s in sides
                ),
                limitations=("The documents disagree. Which cause applies is not decided here.",),
                produced_by=AGENT_NAME,
            )
        )
    return tuple(findings)


# ------------------------------------------------------------------------------------- agent
class KnowledgeRetrievalAgent:
    """Retrieves and organizes troubleshooting knowledge for one failed job. Never raises.

    Args:
        retriever: The knowledge retriever (real Knowledge RAG or ``StubKnowledgeRetriever``).
        llm: The LLM client, used only to group items by cause.
        framer: Frames untrusted text into data blocks inside the prompt budget.
        query_config: Query and collection limits.
        timeout_s: Per-call LLM timeout. ``None`` uses the client default.
        max_tokens: Output token limit. ``None`` uses the client default.
        clock: Monotonic clock in seconds (injected by tests).
        redactor: Cleans free text.
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        framer: PromptFramer,
        *,
        query_config: KnowledgeQueryConfig | None = None,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        redactor: Redactor | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._framer = framer
        self._config = query_config or KnowledgeQueryConfig()
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._clock = clock
        self._redactor = redactor if redactor is not None else Redactor()
        self._system = load_prompt("v1")

    # ---------------------------------------------------------------------------------- public
    def run(
        self, agent_input: AgentInput[KnowledgeRetrievalInput]
    ) -> AgentOutput[KnowledgeRetrievalOutput]:
        """Retrieve knowledge for one job. Always returns a valid ``AgentOutput``."""
        return self.run_with_evidence(agent_input)[0]

    def run_with_evidence(
        self, agent_input: AgentInput[KnowledgeRetrievalInput]
    ) -> tuple[AgentOutput[KnowledgeRetrievalOutput], tuple[EvidenceItem, ...]]:
        """Like :meth:`run`, plus the evidence items to register. Empty unless items exist."""
        started = self._clock()
        try:
            return self._run(agent_input, started)
        except Exception as exc:  # the agent contract: never raise into the caller
            logger.warning("knowledge retrieval failed (%s)", type(exc).__name__)
            error = (
                exc.to_error_info()
                if isinstance(exc, BuildSageError)
                else ErrorInfo(
                    code="knowledge_retrieval.failed",
                    message=f"Knowledge retrieval failed ({type(exc).__name__}).",
                    component=AGENT_NAME,
                    retryable=False,
                )
            )
            return self._failed(error, started), ()

    # -------------------------------------------------------------------------------- internals
    def _run(
        self, agent_input: AgentInput[KnowledgeRetrievalInput], started: float
    ) -> tuple[AgentOutput[KnowledgeRetrievalOutput], tuple[EvidenceItem, ...]]:
        payload = agent_input.payload
        job_id = payload.job.job_id
        limitations: list[str] = []
        outcome = payload.classification.outcome
        if outcome in (ClassificationOutcome.UNSUPPORTED, ClassificationOutcome.UNCLASSIFIED):
            # OD-18 recommendation (b), pending approval: no knowledge retrieval for a failure
            # outside the five categories, because an unfiltered search risks unrelated causes.
            statement = (
                f"No knowledge search was made because the failure is {outcome.value}: it is "
                "outside the five supported categories or could not be classified."
            )
            body = KnowledgeRetrievalOutput(
                findings=(process_finding("not_searched", job_id, statement),)
            )
            return self._output(body, AgentStatus.OK, [statement], (), None, started, False), ()
        plan = plan_queries(
            payload.classification.categories,
            payload.log_facts,
            payload.log_findings_summary,
            config=self._config,
            investigation_id=agent_input.investigation_id,
        )
        if not plan:
            body = KnowledgeRetrievalOutput(
                findings=(process_finding("no_query", job_id, NO_QUERY_STATEMENT),)
            )
            return self._output(
                body, AgentStatus.OK, limitations, ("log_facts",), None, started, False
            ), ()

        outcomes = run_queries(self._retriever, plan)
        statuses = tuple(o.response.status for o in outcomes)
        errors = [o for o in outcomes if o.response.status is RetrievalStatus.ERROR]
        if errors:
            return self._failed(self._retrieval_error(errors), started), ()

        collected = collect_results(outcomes, config=self._config)
        limitations.extend(self._collection_notes(outcomes, collected))
        if not collected.items:
            body = KnowledgeRetrievalOutput(
                findings=(process_finding("none_found", job_id, NO_KNOWLEDGE_STATEMENT),),
                retrieval_status=statuses,
            )
            return self._output(body, AgentStatus.OK, limitations, (), None, started, False), ()

        findings = [
            f
            for n, item in enumerate(collected.items, start=1)
            if (f := document_finding(item, n, job_id, self._redactor)) is not None
        ]
        base = KnowledgeRetrievalOutput(
            items=collected.items, findings=tuple(findings), retrieval_status=statuses
        )
        try:
            framed = self._frame(payload, collected.items)
            draft = self._llm.generate_structured(
                system=framed.system,
                prompt=framed.prompt,
                schema=KnowledgeDraft,
                timeout_s=self._timeout_s,
                max_tokens=self._max_tokens,
            )
            guarded = guard_draft(draft, collected.items, framed.included_ids, self._redactor)
            body = KnowledgeRetrievalOutput(
                items=guarded.items,
                cause_groups=guarded.cause_groups,
                conflicts=guarded.conflicts,
                findings=(
                    *findings,
                    *conflict_findings(
                        guarded.conflicts, guarded.cause_groups, guarded.items, job_id
                    ),
                ),
                retrieval_status=statuses,
            )
            notes = [*guarded.notes, *self._framing_notes(framed)]
        except Exception as exc:  # LLM or guard failure: keep the ungrouped items
            error = self._llm_error(exc)
            notes = [
                f"Cause grouping was not available ({error.code}). The items are ungrouped and "
                "conflicts between documents were not assessed.",
            ]
            return self._output(
                base, AgentStatus.DEGRADED, [*limitations, *notes], (), error, started
            ), collected.evidence
        return self._output(
            body, AgentStatus.OK, [*limitations, *notes], (), None, started
        ), collected.evidence

    def _frame(
        self, payload: KnowledgeRetrievalInput, items: Sequence[KnowledgeItem]
    ) -> FramedPrompt:
        categories = ", ".join(c.value for c in payload.classification.categories) or "none"
        context_lines = [
            f"classification outcome: {payload.classification.outcome.value}",
            f"categories: {categories}",
            f"log facts: {payload.log_facts.model_dump_json(exclude_none=True)}",
            *(f"log finding: {s}" for s in payload.log_findings_summary[:5]),
        ]
        evidence = [
            EvidenceBlock(CONTEXT_BLOCK_ID, "\n".join(context_lines), 100),
            *(
                EvidenceBlock(
                    item.evidence_id, f"[{item.doc_type} {item.doc_id}]\n{item.excerpt}", 50 - rank
                )
                for rank, item in enumerate(items)
            ),
        ]
        ids = ", ".join(item.evidence_id for item in items)
        task = (
            f"Organize these knowledge excerpts. Citable evidence ids: {ids}.\n"
            "Return the JSON object now."
        )
        return self._framer.frame(instructions=self._system, evidence=evidence, task=task)

    @staticmethod
    def _framing_notes(framed: FramedPrompt) -> list[str]:
        notes: list[str] = []
        if framed.dropped_ids:
            notes.append(
                f"{len(framed.dropped_ids)} knowledge excerpt(s) did not fit the prompt and were "
                "not grouped."
            )
        if framed.truncated_ids:
            notes.append(f"{len(framed.truncated_ids)} excerpt(s) were cut to fit the prompt.")
        return notes

    @staticmethod
    def _collection_notes(
        outcomes: Sequence[QueryOutcome], collected: CollectedKnowledge
    ) -> list[str]:
        notes: list[str] = []
        low = [
            o.planned.query_id
            for o in outcomes
            if o.response.status is RetrievalStatus.LOW_CONFIDENCE
        ]
        if low:
            notes.append(
                f"Low retrieval confidence for {', '.join(low)}: the best match is weak, so the "
                "documents may not apply to this failure."
            )
        omitted = sum(o.response.omitted_without_reference for o in outcomes)
        for count, message in (
            (
                omitted + collected.without_reference,
                "result(s) without a knowledge reference were not used",
            ),
            (
                collected.merged_parts,
                "result(s) shared a reference with a better match and were merged",
            ),
            (collected.beyond_limit, "lower-ranked item(s) beyond the item limit were left out"),
        ):
            if count:
                notes.append(f"{count} {message}.")
        return notes

    @staticmethod
    def _retrieval_error(errors: Sequence[QueryOutcome]) -> ErrorInfo:
        first = errors[0].response.error
        if first is not None:
            return first
        return ErrorInfo(  # pragma: no cover - an error response always carries an ErrorInfo
            code="retrieval.error",
            message="The knowledge retriever returned an error.",
            component=AGENT_NAME,
            retryable=False,
        )

    @staticmethod
    def _llm_error(exc: Exception) -> ErrorInfo:
        if isinstance(exc, BuildSageError):
            return exc.to_error_info()
        logger.warning("knowledge grouping stage failed (%s)", type(exc).__name__)
        return ErrorInfo(
            code="knowledge_retrieval.grouping_failed",
            message=f"The grouping stage failed ({type(exc).__name__}).",
            component=AGENT_NAME,
            retryable=False,
        )

    def _duration_ms(self, started: float) -> int:
        return max(0, int((self._clock() - started) * 1000))

    def _failed(self, error: ErrorInfo, started: float) -> AgentOutput[KnowledgeRetrievalOutput]:
        return AgentOutput[KnowledgeRetrievalOutput](
            agent=AGENT_NAME,
            status=AgentStatus.FAILED,
            error=error,
            duration_ms=self._duration_ms(started),
        )

    def _output(
        self,
        body: KnowledgeRetrievalOutput,
        status: AgentStatus,
        limitations: Sequence[str],
        missing_inputs: tuple[str, ...],
        error: ErrorInfo | None,
        started: float,
        used_llm: bool = True,
    ) -> AgentOutput[KnowledgeRetrievalOutput]:
        return AgentOutput[KnowledgeRetrievalOutput](
            agent=AGENT_NAME,
            status=status,
            payload=body,
            limitations=tuple(limitations),
            missing_inputs=missing_inputs,
            error=error,
            model=self._llm.model_name if used_llm else None,
            prompt_version=PROMPT_VERSION if used_llm else None,
            duration_ms=self._duration_ms(started),
        )
