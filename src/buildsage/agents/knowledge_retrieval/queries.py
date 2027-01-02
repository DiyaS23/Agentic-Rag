"""Task 16.1: query templates, per-type queries, and knowledge items with their evidence.

Owner: Developer B. Requirements FR-13.1, FR-13.2, FR-13.3 and FR-13.8.

Planning (:func:`plan_queries`) is a pure, deterministic function of the classification and the
log facts:

* One query per category and document type. A classified job gives two queries (guides and
  incidents) for its category. An ambiguous job gives two queries per candidate category. An
  unsupported or unclassified job gives two queries without a category filter, because there is no
  category to filter on (the report says so through a limitation).
* The text is a category template followed by the log facts. Incident queries start with the error
  signature (``exception_type: message``) copied verbatim, because incident records are indexed by
  their error signature.
* With no log fact and no log finding there is nothing to search for, so no query is planned.

Retrieval (:func:`run_queries`) calls any ``Retriever`` (the real Knowledge RAG or
``StubKnowledgeRetriever``). A retriever that raises, which the contract forbids, is turned into an
``error`` response, so one bad call cannot crash the agent.

Collection (:func:`collect_results`) turns results into ``KnowledgeItem``s and the matching
``EvidenceItem``s, which the orchestrator registers before validation. Items are ranked by
relevance. A result without a knowledge reference is never used. The cause, fix and verification a
document states are taken from the section it came from, so they are always the document's own
words.

Log text reaches the retriever only as query text. It is never an instruction to anything.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from buildsage.contracts.enums import FailureCategory, RetrievalStatus
from buildsage.contracts.evidence import EvidenceItem, KnowledgeRef
from buildsage.contracts.findings import KnowledgeItem
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import LogFacts
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    KnowledgeDocType,
    KnowledgeFilters,
    KnowledgeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    Retriever,
)

logger = logging.getLogger(__name__)

REGISTERED_BY: Final = "knowledge_rag"
"""``registered_by`` of the evidence items built from Knowledge RAG results."""

DOC_TYPES: Final[tuple[KnowledgeDocType, ...]] = ("doc", "incident")
MAX_STATED_CHARS: Final = 2000
MAX_QUERY_TEXT_CHARS: Final = 8000  # RetrievalQuery.text limit

CATEGORY_TEMPLATES: Final[dict[FailureCategory, str]] = {
    FailureCategory.COMPILATION_BUILD: "compilation error build failure",
    FailureCategory.UNIT_TEST: "unit test failure",
    FailureCategory.MISSING_DEPENDENCY: "missing dependency could not resolve artifact",
    FailureCategory.DOCKER_BUILD: "docker build failure",
    FailureCategory.CONFIG_ENV: "missing configuration or environment variable",
}
GENERIC_TEMPLATE: Final = "CI build failure"

_CONTROL: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_CAUSE_SECTIONS: Final = frozenset({"causes", "cause", "root cause", "root causes"})
_FIX_SECTIONS: Final = frozenset({"fix", "fixes"})
_VERIFICATION_SECTIONS: Final = frozenset({"verification"})


@dataclass(frozen=True, slots=True)
class KnowledgeQueryConfig:
    """Limits of query planning and collection.

    Attributes:
        top_k: Results requested per query (``Settings.knowledge_top_k``).
        max_query_chars: Longest query text.
        max_items: Most knowledge items kept, after ranking.
    """

    top_k: int = 5
    max_query_chars: int = 2000
    max_items: int = 10

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= 100:
            msg = "top_k must be in [1, 100]"
            raise ValueError(msg)
        if not 1 <= self.max_query_chars <= MAX_QUERY_TEXT_CHARS:
            msg = f"max_query_chars must be in [1, {MAX_QUERY_TEXT_CHARS}]"
            raise ValueError(msg)
        if self.max_items < 1:
            msg = "max_items must be positive"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class PlannedKnowledgeQuery:
    """One planned retrieval.

    Attributes:
        query_id: Stable label, for example ``unit_test.incident`` or ``any.doc``.
        category: The category filter, or ``None`` for an unfiltered query.
        doc_type: ``doc`` (guides and failure patterns) or ``incident``.
        query: The contract query sent to the retriever.
    """

    query_id: str
    category: FailureCategory | None
    doc_type: KnowledgeDocType
    query: RetrievalQuery


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    """A planned query and the retriever's answer."""

    planned: PlannedKnowledgeQuery
    response: RetrievalResponse


@dataclass(frozen=True, slots=True)
class CollectedKnowledge:
    """Knowledge items, their evidence, and what was left out.

    Attributes:
        items: Ranked items, best first, at most ``max_items``.
        evidence: One evidence item per knowledge item, same order.
        without_reference: Results ignored because they had no knowledge reference.
        merged_parts: Results dropped because a better result had the same reference (two parts
            of one long section share a reference).
        beyond_limit: Items dropped because of ``max_items``.
    """

    items: tuple[KnowledgeItem, ...]
    evidence: tuple[EvidenceItem, ...]
    without_reference: int = 0
    merged_parts: int = 0
    beyond_limit: int = 0


# ------------------------------------------------------------------------------------ planning
def _clean(text: str) -> str:
    return " ".join(_CONTROL.sub(" ", text).split())


def error_signature(facts: LogFacts) -> str | None:
    """The error signature of the log facts, verbatim: ``exception_type: message``.

    Returns ``None`` when neither the exception type nor the message is known.
    """
    parts = [p for p in (facts.exception_type, facts.message) if p and p.strip()]
    if not parts:
        return None
    return ": ".join(p.strip() for p in parts)


def _fact_terms(facts: LogFacts) -> list[str]:
    """Every log fact that helps a search, in a fixed order."""
    terms = [
        facts.failing_test,
        facts.missing_artifact,
        facts.missing_version,
        facts.docker_instruction,
        facts.docker_stage,
        facts.variable_name,
    ]
    terms.extend(frame.symbol or frame.file for frame in facts.stack_frames[:2])
    return [t.strip() for t in terms if t and t.strip()]


def build_query_text(
    category: FailureCategory | None,
    doc_type: KnowledgeDocType,
    facts: LogFacts,
    findings_summary: Sequence[str] = (),
    *,
    max_chars: int = 2000,
) -> str | None:
    """Build the text of one query, or ``None`` when there is nothing to search for.

    Incident queries put the error signature first and verbatim. Guide queries put the category
    template first. The log findings are used only when there is no log fact at all.
    """
    signature = error_signature(facts)
    terms = _fact_terms(facts)
    if signature is None and not terms:
        terms = [s for s in (_clean(x) for x in findings_summary[:3]) if s]
    if signature is None and not terms:
        return None
    template = CATEGORY_TEMPLATES.get(category, GENERIC_TEMPLATE) if category else GENERIC_TEMPLATE
    if doc_type == "incident":
        parts = [signature, *terms, template] if signature else [*terms, template]
    else:
        parts = [template, signature, *terms] if signature else [template, *terms]
    text = " ".join(_CONTROL.sub(" ", p) for p in parts if p)
    return text[:max_chars].strip() or None


def plan_queries(
    categories: Sequence[FailureCategory],
    facts: LogFacts,
    findings_summary: Sequence[str] = (),
    *,
    config: KnowledgeQueryConfig | None = None,
    investigation_id: str | None = None,
) -> tuple[PlannedKnowledgeQuery, ...]:
    """Plan the queries for one job.

    Args:
        categories: The categories to consider (``FailureClassification.categories``). Empty for
            an unsupported or unclassified job, which gives unfiltered queries.
        facts: The log facts.
        findings_summary: Log finding statements, used only when no log fact is known.
        config: Limits.
        investigation_id: For log correlation.

    Returns:
        The planned queries, guides before incidents for each category. Empty when there is
        nothing to search for.
    """
    cfg = config or KnowledgeQueryConfig()
    targets: list[FailureCategory | None] = list(dict.fromkeys(categories)) or [None]
    planned: list[PlannedKnowledgeQuery] = []
    for category in targets:
        for doc_type in DOC_TYPES:
            text = build_query_text(
                category, doc_type, facts, findings_summary, max_chars=cfg.max_query_chars
            )
            if text is None:
                continue
            label = f"{category.value if category else 'any'}.{doc_type}"
            filters = KnowledgeFilters(
                categories=(category,) if category else (), doc_types=(doc_type,)
            )
            planned.append(
                PlannedKnowledgeQuery(
                    query_id=label,
                    category=category,
                    doc_type=doc_type,
                    query=RetrievalQuery(
                        text=text,
                        top_k=cfg.top_k,
                        filters=filters,
                        investigation_id=investigation_id,
                        purpose=f"knowledge_retrieval:{label}",
                    ),
                )
            )
    return tuple(planned)


# ------------------------------------------------------------------------------------ retrieval
def _error_response(query: RetrievalQuery, exc: Exception) -> RetrievalResponse:
    return RetrievalResponse(
        status=RetrievalStatus.ERROR,
        query_echo=query,
        thresholds_applied=AppliedThresholds(top_k=query.top_k),
        error=ErrorInfo(
            code="retrieval.exception",
            message=f"The knowledge retriever raised {type(exc).__name__}.",
            component="knowledge_retrieval",
            retryable=False,
        ),
    )


def run_queries(
    retriever: Retriever, plan: Sequence[PlannedKnowledgeQuery]
) -> tuple[QueryOutcome, ...]:
    """Run every planned query in order. Never raises."""
    outcomes: list[QueryOutcome] = []
    for planned in plan:
        try:
            response = retriever.retrieve(planned.query)
        except Exception as exc:  # the Retriever contract forbids raising; stay safe anyway
            logger.warning("knowledge retriever raised (%s)", type(exc).__name__)
            response = _error_response(planned.query, exc)
        outcomes.append(QueryOutcome(planned, response))
    return tuple(outcomes)


# ------------------------------------------------------------------------------------ collection
def section_role(section: str | None) -> str | None:
    """``cause``, ``fix`` or ``verification`` for a section path such as ``Causes > Cause: X``."""
    if not section:
        return None
    head = section.split(">", 1)[0].strip().lower()
    if head in _CAUSE_SECTIONS:
        return "cause"
    if head in _FIX_SECTIONS:
        return "fix"
    if head in _VERIFICATION_SECTIONS:
        return "verification"
    return None


def _bounded(text: str) -> str | None:
    cleaned = _clean(text)[:MAX_STATED_CHARS].strip()
    return cleaned or None


def stated_fields(section: str | None, content: str) -> tuple[str | None, str | None, str | None]:
    """The cause, fix and verification a chunk states, from its section. Words are the document's.

    For a cause section with a ``Cause: X`` heading, the cause is ``X``. Otherwise the field is the
    chunk text, whitespace-normalized and bounded.
    """
    role = section_role(section)
    if role is None:
        return None, None, None
    if role == "cause":
        last = (section or "").rsplit(">", 1)[-1].strip()
        label = last.split(":", 1)[1].strip() if last.lower().startswith("cause:") else ""
        return _bounded(label) if label else _bounded(content), None, None
    if role == "fix":
        return None, _bounded(content), None
    return None, None, _bounded(content)


def collect_results(
    outcomes: Sequence[QueryOutcome], *, config: KnowledgeQueryConfig | None = None
) -> CollectedKnowledge:
    """Turn the results of successful queries into ranked knowledge items and their evidence.

    Results of ``error`` responses are ignored (the agent fails on them). A result whose reference
    is not a knowledge reference, or whose metadata is not knowledge metadata, is ignored and
    counted. Two results with the same reference keep the more relevant one.
    """
    cfg = config or KnowledgeQueryConfig()
    best: dict[str, tuple[float, int, KnowledgeItem, EvidenceItem]] = {}
    without_reference = 0
    merged = 0
    order = 0
    for outcome in outcomes:
        if outcome.response.status is RetrievalStatus.ERROR:
            continue
        for result in outcome.response.results:
            ref = result.evidence_ref
            meta = result.metadata
            if not isinstance(ref, KnowledgeRef) or not isinstance(meta, KnowledgeResultMetadata):
                without_reference += 1
                continue
            if not result.content.strip():
                without_reference += 1
                continue
            evidence = EvidenceItem.create(
                reference=ref,
                content=result.content,
                registered_by=REGISTERED_BY,
                relevance=result.relevance,
            )
            cause, fix, verification = stated_fields(ref.section, result.content)
            item = KnowledgeItem(
                evidence_id=evidence.evidence_id,
                doc_id=ref.doc_id,
                section=ref.section,
                doc_type=meta.doc_type,
                relevance=result.relevance,
                excerpt=result.content,
                stated_cause=cause,
                stated_fix=fix,
                stated_verification=verification,
            )
            previous = best.get(evidence.evidence_id)
            if previous is not None:
                if previous[3].content_hash != evidence.content_hash:
                    merged += 1
                if previous[0] >= result.relevance:
                    continue
            best[evidence.evidence_id] = (result.relevance, order, item, evidence)
            order += 1
    ranked = sorted(best.values(), key=lambda v: (-v[0], v[2].doc_id, v[2].section or "", v[1]))
    kept = ranked[: cfg.max_items]
    return CollectedKnowledge(
        items=tuple(v[2] for v in kept),
        evidence=tuple(v[3] for v in kept),
        without_reference=without_reference,
        merged_parts=merged,
        beyond_limit=len(ranked) - len(kept),
    )
