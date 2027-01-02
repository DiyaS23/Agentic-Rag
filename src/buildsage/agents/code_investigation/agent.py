"""Code Investigation Agent (task 15.2, FR-12).

Flow of :meth:`CodeInvestigationAgent.run`:

1. ``source_for(repository, commit_sha)`` builds a ``SourceProvider`` and
   ``CodeIndexer.ensure_index`` makes sure the snapshot is indexed. Any failure gives ``failed``
   with a typed ``ErrorInfo`` and no payload (FR-12.10).
2. ``plan_queries`` and ``run_plan`` (task 15.1) retrieve code. An overall retrieval status of
   ``error`` (no usable result and at least one failed call) gives ``failed`` (FR-12.10).
3. Everything that can be derived from the retrieved evidence without a model is built
   deterministically:

   * ``relevant_locations``: one ``CodeLocation`` per retrieved chunk, with the chunk's path and
     line range, the evidence ID, ``is_test``, class and method from the index metadata when
     present, and a reason that names the log fact behind the query. Every location is checked
     with ``CodeInvestigationOutput.location_problems`` and dropped when it fails (FR-12.3).
   * ``mismatches``: one ``LocationMismatch`` per log location whose exact lookups all found
     nothing, with the IDs of the log evidence that names it. A location is never invented
     (FR-12.8).
   * ``findings``: for exact-lookup hits, a ``confirmed_observation`` that only restates what the
     code shows ("File X lines A-B contain ..."), with an excerpt that is a substring of the
     cited code evidence (FR-12.6).
   * ``relationships``: a ``test_to_subject`` edge, only when the retrieved code shows it
     (FR-12.4, see :func:`_test_to_subject`).

   When nothing relevant was retrieved (FR-12.9) the output is ``ok`` with one finding that says
   so. Contract-valid representation: status ``unverified_possibility`` (absence from the index
   does not prove absence from the repository) that cites the log evidence that prompted the
   search with role ``context``. The citations are taken from the log output's findings, never
   invented. With no log evidence at all, the finding has no citations.
4. The LLM drafts further findings and relationships through ``PromptFramer`` into a LOCAL draft
   schema. Code chunks, log facts and log findings reach the model only inside framed data
   blocks. A deterministic guard turns the draft into contract objects:

   * citations may only name code evidence that was shown to the model, or log evidence IDs of
     log findings that were shown to it (the ``log_findings`` block, at most
     ``MAX_LOG_FINDINGS_SHOWN`` findings). When the input has a log evidence view
     (``evidence_view``, schema 1.2) a log ID must also be in that view: an upstream ID that no
     view item backs is dropped in every role, and the deterministic findings and mismatches
     skip it too. Without a view (legacy callers) this trusted check is not possible, so
     orchestration must pass the view. Log citations are context only either way;
   * ``confirmed_observation`` needs a ``supports`` citation of CODE evidence with a verified
     excerpt, and the finding must be a plain code fact. A finding that links the error to the
     code (draft ``kind`` other than ``code_fact``, any log citation, or causal wording) is never
     confirmed (FR-12.7);
   * a ``supports`` citation for an ``evidence_supported_hypothesis`` must point to code evidence;
   * statuses are only ever lowered, relationships need a valid code citation, text is
     sanitized, redacted and bounded, and every drop or downgrade is recorded in ``limitations``.

When the LLM stage fails the output is ``degraded`` and holds the deterministic part. ``run`` never
raises, and the output is always built through the contract models.

Read-only (FR-12.11): the agent only calls the injected interfaces. It writes no file and executes
nothing.

Evidence registration is not part of the agent output. ``run_with_evidence`` returns the code
evidence items (``RetrievalOutcome.evidence``) next to the output and the orchestration layer
registers them. Their IDs are derived from the code references, so
the IDs in this output are the IDs of ``CodeRef`` evidence.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from buildsage.agents.code_investigation.retrieval import (
    CodeRetrievalConfig,
    NotFoundLookup,
    PlannedLookup,
    RetrievalOutcome,
    RetrievalPlan,
    RetrievedCode,
    lookup_label,
    parse_symbol,
    plan_queries,
    run_plan,
)
from buildsage.common.errors import BuildSageError
from buildsage.common.prompting import EvidenceBlock, FramedPrompt, PromptFramer
from buildsage.common.redaction import Redactor
from buildsage.contracts.agents import (
    AgentInput,
    AgentOutput,
    CodeInvestigationInput,
    CodeInvestigationOutput,
)
from buildsage.contracts.enums import (
    AgentStatus,
    CitationRole,
    EpistemicStatus,
    RetrievalStatus,
    SourceType,
)
from buildsage.contracts.evidence import Citation, EvidenceItem, derive_evidence_id
from buildsage.contracts.findings import (
    CodeLocation,
    CodeRelationship,
    InvestigationFinding,
    LocationMismatch,
)
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import LogFacts, RepositoryRef
from buildsage.contracts.protocols import CodeIndexer, CodeLookup, LLMClient, SourceProvider
from buildsage.contracts.retrieval import CodeResultMetadata, Retriever

logger = logging.getLogger(__name__)

AGENT_NAME: Final = "code_investigation"
PROMPT_VERSION: Final = "code_investigation/v1"
PRODUCED_BY_DETERMINISTIC: Final = "code_investigation.deterministic"
PRODUCED_BY_LLM: Final = "code_investigation.llm"

MAX_LOCATIONS: Final = 20
MAX_DETERMINISTIC_FINDINGS: Final = 5
MAX_DETERMINISTIC_RELATIONSHIPS: Final = 5
MAX_LLM_FINDINGS: Final = 8
MAX_LLM_RELATIONSHIPS: Final = 5
MAX_CITATIONS: Final = 5
MAX_FINDING_LIMITATIONS: Final = 3
MAX_MISMATCH_LOG_IDS: Final = 5
MAX_CONTEXT_LOG_IDS: Final = 3
MAX_LOG_FINDINGS_SHOWN: Final = 20
MAX_STATEMENT_CHARS: Final = 1000
MAX_NOTE_CHARS: Final = 500
MAX_SYMBOL_CHARS: Final = 512
MAX_EXCERPT_CHARS: Final = 1000
MAX_LINE_EXCERPT_CHARS: Final = 200

INDEX_BLOCK_ID: Final = "code_index"
FACTS_BLOCK_ID: Final = "log_facts"
LOG_FINDINGS_BLOCK_ID: Final = "log_findings"

_CONTROL: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_CAUSAL: Final = re.compile(
    r"\b(?:cause[sd]?|because|due to|root cause|results? in|leads? to|responsible|explains?)\b",
    re.IGNORECASE,
)
_CLASS_DECL: Final = re.compile(r"\b(?:class|interface|record|enum)\s+([A-Za-z_]\w*)")
_TEST_CLASS: Final = re.compile(r"(?:Tests?|IT)$")
_ORIGIN_LOCATION: Final = re.compile(r"\((?P<file>[^():]+):(?P<line>\d+)\)\s*$")
_ORIGIN_SYMBOL: Final = re.compile(r"^(?:stack_frame|failing_test)\s+(?P<symbol>\S+)")
_SKIP_LINE_PREFIXES: Final = ("package ", "import ", "//", "/*", "*", "@")
_SEMANTIC_REASONS: Final = {
    "semantic:production": (
        "Matched the search for production code built from the log's exception, message and "
        "application frames."
    ),
    "semantic:test": (
        "Matched the search for test code built from the failing test and the log's exception."
    ),
}


# ------------------------------------------------------------------------------- draft schema
class DraftCitation(BaseModel):
    """A citation as the LLM wrote it. Not trusted until the guard has checked it."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str
    role: CitationRole
    observed_excerpt: str | None = None


class DraftCodeFinding(BaseModel):
    """A finding as the LLM wrote it.

    ``kind`` defaults to ``link``, the cautious value: only a ``code_fact`` can be confirmed.
    """

    model_config = ConfigDict(extra="ignore")

    statement: str
    status: EpistemicStatus
    kind: str = "link"
    citations: list[DraftCitation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DraftRelationship(BaseModel):
    """A code relationship as the LLM wrote it. ``kind`` is checked by the guard."""

    model_config = ConfigDict(extra="ignore")

    kind: str
    from_symbol: str
    to_symbol: str
    citations: list[DraftCitation] = Field(default_factory=list)


class CodeInvestigationDraft(BaseModel):
    """The structure the LLM must fill. The guard turns it into contract objects."""

    model_config = ConfigDict(extra="ignore")

    findings: list[DraftCodeFinding] = Field(default_factory=list)
    relationships: list[DraftRelationship] = Field(default_factory=list)


# ------------------------------------------------------------------------------------ helpers
def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _clean_text(text: str, limit: int, redactor: Redactor) -> str:
    cleaned = _normalize_ws(_CONTROL.sub(" ", text))
    return redactor.redact_text(cleaned)[:limit].strip()


def load_prompt(version: str = "v1") -> str:
    """Read a versioned system prompt from the package data."""
    resource = resources.files("buildsage.agents.code_investigation").joinpath(
        "prompts", f"{version}.md"
    )
    return resource.read_text(encoding="utf-8")


def _meta(item: RetrievedCode) -> CodeResultMetadata | None:
    meta = item.result.metadata
    return meta if isinstance(meta, CodeResultMetadata) else None


def _informative_line(content: str) -> str | None:
    """First line that says something about the file: not blank, package, import or comment."""
    first_non_blank: str | None = None
    for raw in content.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if first_non_blank is None:
            first_non_blank = line
        if not line.startswith(_SKIP_LINE_PREFIXES):
            return line[:MAX_LINE_EXCERPT_CHARS]
    return first_non_blank[:MAX_LINE_EXCERPT_CHARS] if first_non_blank else None


def _line_matching(content: str, pattern: re.Pattern[str]) -> str | None:
    for raw in content.split("\n"):
        line = raw.strip()
        if line and pattern.search(line):
            return line[:MAX_LINE_EXCERPT_CHARS]
    return None


def _class_of(item: RetrievedCode) -> str | None:
    """Class a chunk belongs to: index metadata first, then the Java file name."""
    meta = _meta(item)
    if meta is not None and meta.class_name:
        return meta.class_name
    name = item.reference.path.rsplit("/", 1)[-1]
    return name[:-5] if name.endswith(".java") else None


def _subject_name(test_class: str) -> str | None:
    stripped = _TEST_CLASS.sub("", test_class)
    if stripped == test_class and test_class.startswith("Test"):
        stripped = test_class[len("Test") :]
    return stripped or None


def _test_class_names(facts: LogFacts) -> set[str]:
    """Names of the test classes the log names (failing test and test stack frames)."""
    names: set[str] = set()
    symbols = [facts.failing_test, *(frame.symbol for frame in facts.stack_frames)]
    for symbol in symbols:
        parsed = parse_symbol(symbol) if symbol else None
        if parsed is not None and (
            _TEST_CLASS.search(parsed.outer_class) or parsed.outer_class.startswith("Test")
        ):
            names.add(parsed.outer_class)
    return names


def _backed_log_ids(payload: CodeInvestigationInput) -> frozenset[str] | None:
    """IDs of the registered log evidence in the input's view, or ``None`` without a view."""
    if not payload.evidence_view:
        return None
    return frozenset(e.evidence_id for e in payload.evidence_view)


def _log_texts(findings: Sequence[InvestigationFinding]) -> dict[str, str]:
    """Citable log evidence: its ID and the (normalized) excerpts that the log findings quote."""
    parts: dict[str, list[str]] = {}
    for finding in findings:
        for cit in finding.citations:
            bucket = parts.setdefault(cit.evidence_id, [])
            if cit.observed_excerpt:
                bucket.append(_normalize_ws(cit.observed_excerpt))
    return {key: " \n ".join(values) for key, values in parts.items()}


# ------------------------------------------------------------------------ deterministic part
@dataclass(slots=True)
class _Deterministic:
    """Everything derived from the retrieved evidence without the model."""

    locations: tuple[CodeLocation, ...] = ()
    relationships: tuple[CodeRelationship, ...] = ()
    findings: tuple[InvestigationFinding, ...] = ()
    mismatches: tuple[LocationMismatch, ...] = ()
    notes: list[str] = field(default_factory=list)


def _evidence_id(item: RetrievedCode) -> str:
    return derive_evidence_id(item.reference)


def _reason(item: RetrievedCode, plan: RetrievalPlan, redactor: Redactor) -> str:
    if item.origin == "lookup":
        for planned in plan.lookups:
            if lookup_label(planned.query) == item.label:
                return _clean_text(_lookup_reason(planned), MAX_STATEMENT_CHARS, redactor)
        return f"Found by the exact lookup for a location named in the log ({item.label})."
    known = _SEMANTIC_REASONS.get(item.label)
    if known is not None:
        return known
    return _clean_text(
        f"Matched the category query {item.label} (build, dependency, container or "
        "configuration files for the failure category).",
        MAX_STATEMENT_CHARS,
        redactor,
    )


def _lookup_reason(planned: PlannedLookup) -> str:
    origins = [planned.origin, *planned.shared_origins]
    return "Named in the log: " + "; ".join(origins) + "."


def _build_locations(
    outcome: RetrievalOutcome,
    plan: RetrievalPlan,
    registry: Mapping[str, EvidenceItem],
    redactor: Redactor,
) -> tuple[tuple[CodeLocation, ...], list[str]]:
    notes: list[str] = []
    built: list[CodeLocation] = []
    invalid = 0
    for item in outcome.results:
        meta = _meta(item)
        if meta is None:
            invalid += 1
            continue
        ref = item.reference
        try:
            built.append(
                CodeLocation(
                    evidence_id=_evidence_id(item),
                    path=ref.path,
                    start_line=ref.start_line,
                    end_line=ref.end_line,
                    class_name=meta.class_name,
                    method_name=meta.method_name,
                    is_test=meta.is_test,
                    reason=_reason(item, plan, redactor),
                )
            )
        except ValueError:
            invalid += 1
    if invalid:
        notes.append(f"{invalid} retrieved chunk(s) could not be reported as a location.")
    if len(built) > MAX_LOCATIONS:
        notes.append(
            f"{len(built) - MAX_LOCATIONS} further location(s) beyond the limit of "
            f"{MAX_LOCATIONS} were not reported."
        )
        built = built[:MAX_LOCATIONS]
    candidate = CodeInvestigationOutput(
        relevant_locations=tuple(built), retrieval_status=outcome.status
    )
    problems = candidate.location_problems(registry)
    if problems:
        bad = {int(m.group(1)) for p in problems if (m := re.match(r"location (\d+)", p))}
        built = [loc for i, loc in enumerate(built) if i not in bad]
        notes.append(
            f"{len(bad)} location(s) were dropped because they do not match their evidence."
        )
    return tuple(built), notes


def _origin_tokens(origin: str) -> list[str]:
    """Strings that identify a log location inside log findings (symbol, Class.method, file)."""
    tokens: list[str] = []
    symbol = _ORIGIN_SYMBOL.match(origin)
    if symbol is not None and symbol.group("symbol") != "?":
        full = symbol.group("symbol")
        tokens.append(full)
        parts = full.rsplit(".", 2)
        if len(parts) == 3:
            tokens.append(".".join(parts[1:]))
    location = _ORIGIN_LOCATION.search(origin)
    if location is not None and location.group("file") != "?":
        tokens.append(location.group("file"))
    return [t for t in dict.fromkeys(tokens) if len(t) >= 4]


def _log_ids_for(
    origin: str,
    findings: Sequence[InvestigationFinding],
    backed: frozenset[str] | None = None,
) -> tuple[list[str], bool]:
    """Log evidence IDs of the findings that mention the location. ``False`` means no match.

    ``backed`` is the set of registered log IDs (the input's evidence view). ``None`` means no
    view was given, so every upstream ID is kept.
    """
    tokens = _origin_tokens(origin)
    found: list[str] = []
    for finding in findings:
        haystack = " ".join(
            [finding.statement, *(c.observed_excerpt or "" for c in finding.citations)]
        )
        if any(token in haystack for token in tokens):
            found.extend(
                c.evidence_id
                for c in finding.citations
                if backed is None or c.evidence_id in backed
            )
    unique = list(dict.fromkeys(found))
    return unique[:MAX_MISMATCH_LOG_IDS], bool(unique)


def _all_log_ids(
    findings: Sequence[InvestigationFinding], backed: frozenset[str] | None = None
) -> list[str]:
    return list(
        dict.fromkeys(
            c.evidence_id
            for f in findings
            for c in f.citations
            if backed is None or c.evidence_id in backed
        )
    )


def _build_mismatches(
    not_found: Sequence[NotFoundLookup],
    findings: Sequence[InvestigationFinding],
    repository: str,
    commit_sha: str,
    redactor: Redactor,
    backed: frozenset[str] | None = None,
) -> tuple[tuple[LocationMismatch, ...], list[str]]:
    mismatches: list[LocationMismatch] = []
    notes: list[str] = []
    guessed = 0
    for entry in not_found:
        ids, matched = _log_ids_for(entry.origin, findings, backed)
        if not matched:
            ids = _all_log_ids(findings, backed)[:MAX_CONTEXT_LOG_IDS]
            guessed += 1
        path = next((q.path for q in entry.queries if q.path), None)
        location = _ORIGIN_LOCATION.search(entry.origin)
        line = int(location.group("line")) if location and path and location.group("line") else None
        description = _clean_text(
            f"The log names {entry.origin}, but the code index for {repository} at "
            f"{commit_sha[:12]} has no matching code.",
            1000,
            redactor,
        )
        try:
            mismatches.append(
                LocationMismatch(
                    description=description,
                    path=path,
                    line=line if line and line >= 1 else None,
                    log_evidence_ids=tuple(ids),
                )
            )
        except ValueError:
            notes.append("A location mismatch could not be reported.")
    if guessed:
        notes.append(
            f"{guessed} mismatch(es) list the job's log evidence because no log finding quotes "
            "the missing location."
        )
    return tuple(mismatches), notes


def _observation_findings(
    outcome: RetrievalOutcome, job_id: int
) -> tuple[InvestigationFinding, ...]:
    """Confirmed observations that restate what the code of an exact-lookup hit shows."""
    out: list[InvestigationFinding] = []
    for item in outcome.results:
        if item.origin != "lookup" or len(out) >= MAX_DETERMINISTIC_FINDINGS:
            continue
        line = _informative_line(item.result.content)
        if line is None or line not in item.result.content:
            continue
        ref = item.reference
        meta = _meta(item)
        kind = "Test file" if meta is not None and meta.is_test else "File"
        out.append(
            InvestigationFinding(
                finding_id=f"code.observation.{job_id}.{len(out) + 1}",
                job_id=job_id,
                source=SourceType.CODE,
                statement=(
                    f"{kind} {ref.path} lines {ref.start_line}-{ref.end_line} contain: {line}"
                ),
                status=EpistemicStatus.CONFIRMED_OBSERVATION,
                citations=(
                    Citation(
                        evidence_id=_evidence_id(item),
                        role=CitationRole.SUPPORTS,
                        observed_excerpt=line,
                    ),
                ),
                limitations=("States only what the retrieved code shows.",),
                produced_by=PRODUCED_BY_DETERMINISTIC,
            )
        )
    return tuple(out)


def _test_to_subject(outcome: RetrievalOutcome, facts: LogFacts) -> tuple[CodeRelationship, ...]:
    """``test_to_subject`` edges that the retrieved code shows (FR-12.4).

    An edge ``XTest -> X`` is created only when all of these hold:

    * ``XTest`` is a test class that the log names (the failing test or a test stack frame);
    * a retrieved test chunk belongs to ``XTest`` and a retrieved production chunk belongs to ``X``;
    * a line of the test chunk references ``X`` as a whole word (a type, ``new X(``, a field or a
      mock declaration). ``XTest`` itself does not count.

    The edge cites both chunks with role ``supports``. The excerpts are the referencing line of the
    test chunk and the declaration line of the production chunk, both copied from the evidence.
    """
    test_names = _test_class_names(facts)
    if not test_names:
        return ()
    edges: list[CodeRelationship] = []
    seen: set[tuple[str, str]] = set()
    for test in outcome.results:
        meta = _meta(test)
        test_class = _class_of(test)
        if meta is None or not meta.is_test or test_class not in test_names:
            continue
        subject = _subject_name(test_class)
        if subject is None or (test_class, subject) in seen:
            continue
        reference = re.compile(rf"\b{re.escape(subject)}\b")
        ref_line = _line_matching(test.result.content, reference)
        if ref_line is None:
            continue
        for prod in outcome.results:
            prod_meta = _meta(prod)
            if prod_meta is None or prod_meta.is_test or _class_of(prod) != subject:
                continue
            decl = re.compile(rf"\b(?:class|interface|record|enum)\s+{re.escape(subject)}\b")
            decl_line = _line_matching(prod.result.content, decl)
            if decl_line is None:
                continue
            seen.add((test_class, subject))
            edges.append(
                CodeRelationship(
                    kind="test_to_subject",
                    from_symbol=test_class,
                    to_symbol=subject,
                    citations=(
                        Citation(
                            evidence_id=_evidence_id(test),
                            role=CitationRole.SUPPORTS,
                            observed_excerpt=ref_line,
                        ),
                        Citation(
                            evidence_id=_evidence_id(prod),
                            role=CitationRole.SUPPORTS,
                            observed_excerpt=decl_line,
                        ),
                    ),
                )
            )
            break
        if len(edges) >= MAX_DETERMINISTIC_RELATIONSHIPS:
            break
    return tuple(edges)


def _no_code_finding(
    job_id: int,
    log_findings: Sequence[InvestigationFinding],
    has_facts: bool,
    backed: frozenset[str] | None = None,
) -> InvestigationFinding:
    """The "no relevant code found" finding (FR-12.9).

    It is an ``unverified_possibility``: the index may simply lack the code. It cites, with role
    ``context``, the log evidence that prompted the search, taken from the log output's findings.
    """
    ids = _all_log_ids(log_findings, backed)[:MAX_CONTEXT_LOG_IDS]
    reason = (
        "No relevant code was found in the code index for the failure."
        if has_facts
        else "No relevant code was found because the log analysis gave no facts to search with."
    )
    return InvestigationFinding(
        finding_id=f"code.no_relevant_code.{job_id}",
        job_id=job_id,
        source=SourceType.CODE,
        statement=reason,
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY,
        citations=tuple(Citation(evidence_id=i, role=CitationRole.CONTEXT) for i in ids),
        limitations=(
            "Absence from the code index does not prove that the code is absent from the "
            "repository.",
        ),
        produced_by=PRODUCED_BY_DETERMINISTIC,
    )


# ------------------------------------------------------------------------------------- guard
@dataclass(frozen=True, slots=True)
class _Source:
    """Citable evidence as the guard sees it."""

    text: str
    is_code: bool


@dataclass(slots=True)
class _GuardReport:
    findings: list[InvestigationFinding] = field(default_factory=list)
    relationships: list[CodeRelationship] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class _Guard:
    """Deterministic checks between the LLM draft and the contract output."""

    def __init__(self, job_id: int, sources: Mapping[str, _Source], redactor: Redactor) -> None:
        self._job_id = job_id
        self._sources = sources
        self._redactor = redactor

    def check(
        self,
        draft: CodeInvestigationDraft,
        existing_findings: Sequence[InvestigationFinding],
        existing_relationships: Sequence[CodeRelationship],
    ) -> _GuardReport:
        report = _GuardReport()
        counts = {
            "ids": 0,
            "excerpts": 0,
            "downgraded": 0,
            "dropped_findings": 0,
            "duplicates": 0,
            "dropped_relationships": 0,
        }
        seen = {self._key(f) for f in existing_findings}
        if len(draft.findings) > MAX_LLM_FINDINGS:
            report.notes.append(
                f"{len(draft.findings) - MAX_LLM_FINDINGS} LLM finding(s) beyond the limit of "
                f"{MAX_LLM_FINDINGS} were ignored."
            )
        for item in draft.findings[:MAX_LLM_FINDINGS]:
            statement = _clean_text(item.statement, MAX_STATEMENT_CHARS, self._redactor)
            citations, bad_ids, bad_excerpts = self._citations(item.citations)
            counts["ids"] += bad_ids
            counts["excerpts"] += bad_excerpts
            if not statement or not citations:
                counts["dropped_findings"] += 1
                continue
            status, note = self._status(item, statement, citations)
            limitations = [
                t
                for t in (
                    _clean_text(x, MAX_NOTE_CHARS, self._redactor)
                    for x in item.limitations[:MAX_FINDING_LIMITATIONS]
                )
                if t
            ]
            if note:
                counts["downgraded"] += 1
                limitations.append(note)
            finding = InvestigationFinding(
                finding_id=f"code.llm.{self._job_id}.{len(report.findings) + 1}",
                job_id=self._job_id,
                source=SourceType.CODE,
                statement=statement,
                status=status,
                citations=citations,
                limitations=tuple(limitations),
                produced_by=PRODUCED_BY_LLM,
            )
            key = self._key(finding)
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            report.findings.append(finding)
        known = {(r.kind, r.from_symbol, r.to_symbol) for r in existing_relationships}
        for rel in draft.relationships[:MAX_LLM_RELATIONSHIPS]:
            built = self._relationship(rel, counts)
            if built is None:
                counts["dropped_relationships"] += 1
                continue
            key3 = (built.kind, built.from_symbol, built.to_symbol)
            if key3 in known:
                counts["duplicates"] += 1
                continue
            known.add(key3)
            report.relationships.append(built)
        for count, message in (
            (counts["ids"], "citation(s) to evidence that was not available to the model"),
            (counts["excerpts"], "excerpt(s) that do not occur in the cited evidence"),
            (counts["downgraded"], "finding(s) downgraded (see their limitations)"),
            (
                counts["dropped_findings"],
                "LLM finding(s) dropped because no valid citation remained",
            ),
            (
                counts["dropped_relationships"],
                "LLM relationship(s) dropped because they lacked a valid code citation or a "
                "valid kind or symbol",
            ),
            (counts["duplicates"], "duplicate LLM finding(s) or relationship(s) removed"),
        ):
            if count:
                report.notes.append(f"Guard: {count} {message}.")
        return report

    def _relationship(
        self, rel: DraftRelationship, counts: dict[str, int]
    ) -> CodeRelationship | None:
        if rel.kind not in ("test_to_subject", "caller_to_callee"):
            return None
        source = _clean_text(rel.from_symbol, MAX_SYMBOL_CHARS, self._redactor)
        target = _clean_text(rel.to_symbol, MAX_SYMBOL_CHARS, self._redactor)
        citations, bad_ids, bad_excerpts = self._citations(rel.citations)
        counts["ids"] += bad_ids
        counts["excerpts"] += bad_excerpts
        if (
            not source
            or not target
            or not any(self._sources[c.evidence_id].is_code for c in citations)
        ):
            return None
        return CodeRelationship(
            kind="test_to_subject" if rel.kind == "test_to_subject" else "caller_to_callee",
            from_symbol=source,
            to_symbol=target,
            citations=citations,
        )

    def _citations(self, drafts: Sequence[DraftCitation]) -> tuple[tuple[Citation, ...], int, int]:
        out: list[Citation] = []
        seen: set[tuple[str, str, str | None]] = set()
        bad_ids = 0
        bad_excerpts = 0
        for cit in drafts:
            source = self._sources.get(cit.evidence_id)
            if source is None:
                bad_ids += 1
                continue
            excerpt = self._excerpt(cit.observed_excerpt, source.text)
            if cit.observed_excerpt and excerpt is None:
                bad_excerpts += 1
            # Log evidence cannot be verified here (no EvidenceItem behind it), so it is
            # context only, as the prompt instructs. Only retrieved code can support a claim.
            role = (
                CitationRole.CONTEXT
                if cit.role is CitationRole.SUPPORTS and not source.is_code
                else cit.role
            )
            key = (cit.evidence_id, role.value, excerpt)
            if key in seen or len(out) >= MAX_CITATIONS:
                continue
            seen.add(key)
            out.append(Citation(evidence_id=cit.evidence_id, role=role, observed_excerpt=excerpt))
        return tuple(out), bad_ids, bad_excerpts

    @staticmethod
    def _excerpt(excerpt: str | None, text: str) -> str | None:
        """Return the excerpt when it occurs in the evidence text (whitespace normalized)."""
        if not excerpt:
            return None
        cut = _normalize_ws(excerpt[:MAX_EXCERPT_CHARS])
        return cut if cut and cut in text else None

    def _status(
        self, item: DraftCodeFinding, statement: str, citations: Sequence[Citation]
    ) -> tuple[EpistemicStatus, str | None]:
        """Final status. A status is only ever lowered."""
        code_supports = [
            c
            for c in citations
            if c.role is CitationRole.SUPPORTS and self._sources[c.evidence_id].is_code
        ]
        verified = any(c.observed_excerpt for c in code_supports)
        is_link = (
            item.kind != "code_fact"
            or any(not self._sources[c.evidence_id].is_code for c in citations)
            or _CAUSAL.search(statement) is not None
        )
        requested = item.status
        lowered = (
            EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
            if code_supports
            else EpistemicStatus.UNVERIFIED_POSSIBILITY
        )
        if requested is EpistemicStatus.CONFIRMED_OBSERVATION:
            if is_link:
                return lowered, (
                    f"Downgraded from confirmed_observation to {lowered.value}: a link between "
                    "the error and the code is never a confirmed observation."
                )
            if verified:
                return EpistemicStatus.CONFIRMED_OBSERVATION, None
            return lowered, (
                f"Downgraded from confirmed_observation to {lowered.value}: no excerpt that "
                "occurs in the cited code."
            )
        if requested is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS and not code_supports:
            return EpistemicStatus.UNVERIFIED_POSSIBILITY, (
                "Downgraded from evidence_supported_hypothesis to unverified_possibility: "
                "no supporting code citation."
            )
        return requested, None

    @staticmethod
    def _key(finding: InvestigationFinding) -> tuple[str, str, tuple[tuple[str, str, str], ...]]:
        cites = tuple(
            sorted(
                (c.evidence_id, c.role.value, c.observed_excerpt or "") for c in finding.citations
            )
        )
        return _normalize_ws(finding.statement).lower(), finding.status.value, cites


@dataclass(frozen=True, slots=True)
class CodeInvestigationResult:
    """Agent output plus the code evidence items that the output cites.

    Attributes:
        output: The agent output, identical to what ``run`` returns.
        evidence: Code ``EvidenceItem``s retrieved in this run, unique by ``evidence_id`` and
            sorted by it. Empty on ``failed`` and when nothing was retrieved.
    """

    output: AgentOutput[CodeInvestigationOutput]
    evidence: tuple[EvidenceItem, ...] = ()


def _unique_evidence(items: Sequence[EvidenceItem]) -> tuple[EvidenceItem, ...]:
    unique = {item.evidence_id: item for item in items}
    return tuple(unique[key] for key in sorted(unique))


def _missing_code_ids(
    output: AgentOutput[CodeInvestigationOutput],
    payload: CodeInvestigationInput,
    evidence: Sequence[EvidenceItem],
) -> list[str]:
    """Code evidence IDs the output references that are not in ``evidence``.

    Log evidence IDs (those cited by the log output) are registered upstream and are skipped.
    """
    if output.payload is None:
        return []
    log_ids = {c.evidence_id for f in payload.log_output.findings for c in f.citations}
    registered = {e.evidence_id for e in evidence}
    used = {loc.evidence_id for loc in output.payload.relevant_locations}
    for finding in output.payload.findings:
        used.update(c.evidence_id for c in finding.citations)
    for rel in output.payload.relationships:
        used.update(c.evidence_id for c in rel.citations)
    return sorted(i for i in used - registered if i not in log_ids)


# ------------------------------------------------------------------------------------- agent
class CodeInvestigationAgent:
    """Connects the log findings of one failed job to source and test code. ``run`` never raises.

    Orchestration must call :meth:`run_with_evidence` and register ``result.evidence`` in the
    Evidence Registry before evidence validation. Otherwise the validator finds every code
    citation and ``CodeLocation.evidence_id`` unknown.

    Args:
        llm: The LLM client.
        framer: Frames untrusted code and log text into data blocks inside the prompt budget.
        retriever: Semantic code retriever (``Retriever``).
        lookup: Exact lookup (``CodeLookup``), often the same object as ``retriever``.
        indexer: Makes sure the snapshot is indexed before retrieval.
        source_for: Builds the ``SourceProvider`` of a repository snapshot for ``ensure_index``.
            Injected because the agent input only carries the repository and commit.
        config: Retrieval tuning. Defaults to ``CodeRetrievalConfig()``.
        timeout_s: Per-call LLM timeout. ``None`` uses the client default.
        max_tokens: Output token limit. ``None`` uses the client default.
        clock: Monotonic clock in seconds (injected by tests).
        redactor: Cleans LLM free text and text derived from the logs.
    """

    def __init__(
        self,
        llm: LLMClient,
        framer: PromptFramer,
        retriever: Retriever,
        lookup: CodeLookup,
        indexer: CodeIndexer,
        source_for: Callable[[RepositoryRef, str], SourceProvider],
        *,
        config: CodeRetrievalConfig | None = None,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        redactor: Redactor | None = None,
    ) -> None:
        self._llm = llm
        self._framer = framer
        self._retriever = retriever
        self._lookup = lookup
        self._indexer = indexer
        self._source_for = source_for
        self._config = config if config is not None else CodeRetrievalConfig()
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._clock = clock
        self._redactor = redactor if redactor is not None else Redactor()
        self._system = load_prompt("v1")

    # ---------------------------------------------------------------------------------- public
    def run(
        self, agent_input: AgentInput[CodeInvestigationInput]
    ) -> AgentOutput[CodeInvestigationOutput]:
        """Investigate the code for one failed job. Always returns a valid ``AgentOutput``.

        Thin wrapper over :meth:`run_with_evidence` that drops the evidence items.
        """
        return self.run_with_evidence(agent_input).output

    def run_with_evidence(
        self, agent_input: AgentInput[CodeInvestigationInput]
    ) -> CodeInvestigationResult:
        """Investigate and also return the code evidence items retrieved in this run. Never raises.

        ``evidence`` is empty when the status is ``failed`` or nothing was retrieved. Otherwise it
        holds the ``EvidenceItem``s built by ``run_plan``, unique by ``evidence_id`` and sorted by
        it. Every code evidence ID referenced by the output is in ``evidence``.
        """
        started = self._clock()
        try:
            output, evidence = self._run(agent_input, started)
            missing = _missing_code_ids(output, agent_input.payload, evidence)
            if missing:
                logger.warning("code investigation output cites unregistered code evidence")
                return CodeInvestigationResult(
                    output=self._failed(
                        started,
                        RuntimeError("unregistered code evidence"),
                        "code_investigation.evidence_mismatch",
                        "The evidence check",
                    ),
                    evidence=(),
                )
            return CodeInvestigationResult(output=output, evidence=evidence)
        except Exception as exc:  # the agent contract: never raise into the caller
            logger.warning("code investigation failed (%s)", type(exc).__name__)
            return CodeInvestigationResult(
                output=self._failed(started, exc, "code_investigation.failed", "The investigation"),
                evidence=(),
            )

    # -------------------------------------------------------------------------------- internals
    def _duration_ms(self, started: float) -> int:
        return max(0, int((self._clock() - started) * 1000))

    def _failed(
        self, started: float, exc: Exception | ErrorInfo, code: str, what: str
    ) -> AgentOutput[CodeInvestigationOutput]:
        if isinstance(exc, ErrorInfo):
            error = exc
        elif isinstance(exc, BuildSageError):
            error = exc.to_error_info()
        else:
            error = ErrorInfo(
                code=code,
                message=f"{what} failed ({type(exc).__name__}).",
                component=AGENT_NAME,
                retryable=False,
            )
        return AgentOutput[CodeInvestigationOutput](
            agent=AGENT_NAME,
            status=AgentStatus.FAILED,
            error=error,
            duration_ms=self._duration_ms(started),
        )

    def _run(
        self, agent_input: AgentInput[CodeInvestigationInput], started: float
    ) -> tuple[AgentOutput[CodeInvestigationOutput], tuple[EvidenceItem, ...]]:
        payload = agent_input.payload
        try:
            source = self._source_for(payload.repository, payload.commit_sha)
            self._indexer.ensure_index(source)
        except Exception as exc:  # any index or source failure is a typed failure (FR-12.10)
            return self._failed(started, exc, "code_investigation.index_failed", "Indexing"), ()
        facts = payload.log_output.extracted
        plan = plan_queries(
            facts,
            payload.classification,
            repository=payload.repository,
            commit_sha=payload.commit_sha,
            config=self._config,
        )
        try:
            outcome = run_plan(plan, self._retriever, self._lookup)
        except Exception as exc:
            return (
                self._failed(started, exc, "code_investigation.retrieval_failed", "Retrieval"),
                (),
            )
        if outcome.status is RetrievalStatus.ERROR:
            error = outcome.errors[0].error if outcome.errors else None
            return (
                self._failed(
                    started,
                    error if error is not None else RuntimeError("retrieval error"),
                    "code_investigation.retrieval_failed",
                    "Retrieval",
                ),
                (),
            )
        evidence = _unique_evidence(outcome.evidence)
        missing_inputs = ("log_facts",) if facts == LogFacts() else ()
        det = self._deterministic(payload, plan, outcome, facts)
        limitations = [*det.notes, *self._retrieval_notes(outcome)]
        if outcome.status is RetrievalStatus.NO_RELEVANT_RESULTS:
            limitations.append("No relevant code was retrieved, so the LLM was not called.")
            return (
                self._output(
                    det,
                    outcome.status,
                    AgentStatus.OK,
                    limitations,
                    missing_inputs,
                    None,
                    started,
                    used_llm=False,
                ),
                evidence,
            )
        try:
            framed = self._frame(payload, plan, outcome)
            draft = self._llm.generate_structured(
                system=framed.system,
                prompt=framed.prompt,
                schema=CodeInvestigationDraft,
                timeout_s=self._timeout_s,
                max_tokens=self._max_tokens,
            )
            merged, notes = self._merge(payload, outcome, framed, draft, det)
            return (
                self._output(
                    merged,
                    outcome.status,
                    AgentStatus.OK,
                    [*limitations, *notes],
                    missing_inputs,
                    None,
                    started,
                ),
                evidence,
            )
        except Exception as exc:  # LLM or guard failure: keep the deterministic part
            return (
                self._degraded(det, outcome.status, limitations, missing_inputs, exc, started),
                evidence,
            )

    def _deterministic(
        self,
        payload: CodeInvestigationInput,
        plan: RetrievalPlan,
        outcome: RetrievalOutcome,
        facts: LogFacts,
    ) -> _Deterministic:
        job_id = payload.job.job_id
        log_findings = payload.log_output.findings
        registry = {e.evidence_id: e for e in outcome.evidence}
        backed = _backed_log_ids(payload)
        det = _Deterministic()
        if backed is not None:
            unbacked = len(_all_log_ids(log_findings)) - len(_all_log_ids(log_findings, backed))
            if unbacked:
                det.notes.append(
                    f"{unbacked} upstream log evidence ID(s) are not in the log evidence view "
                    "and were not cited."
                )
        det.locations, notes = _build_locations(outcome, plan, registry, self._redactor)
        det.notes.extend(notes)
        det.mismatches, notes = _build_mismatches(
            outcome.not_found_lookups,
            log_findings,
            payload.repository.full_name,
            payload.commit_sha,
            self._redactor,
            backed,
        )
        det.notes.extend(notes)
        findings = list(_observation_findings(outcome, job_id))
        det.relationships = _test_to_subject(outcome, facts)
        if outcome.status is RetrievalStatus.NO_RELEVANT_RESULTS:
            findings.append(_no_code_finding(job_id, log_findings, facts != LogFacts(), backed))
        det.findings = tuple(findings)
        return det

    @staticmethod
    def _retrieval_notes(outcome: RetrievalOutcome) -> list[str]:
        notes: list[str] = []
        if outcome.status is RetrievalStatus.LOW_CONFIDENCE:
            notes.append(
                "Retrieval confidence was low: every retained result came from a low-confidence "
                "query, so the code may be unrelated to the failure."
            )
        if outcome.errors:
            codes = ", ".join(sorted({e.error.code for e in outcome.errors}))
            notes.append(
                f"{len(outcome.errors)} retrieval call(s) failed ({codes}). Results may be "
                "incomplete."
            )
        if outcome.dropped:
            notes.append(
                f"{len(outcome.dropped)} retrieved result(s) were dropped because their "
                "reference did not match the investigated snapshot."
            )
        return notes

    def _frame(
        self, payload: CodeInvestigationInput, plan: RetrievalPlan, outcome: RetrievalOutcome
    ) -> FramedPrompt:
        facts = payload.log_output.extracted
        index_lines: list[str] = []
        blocks: list[EvidenceBlock] = []
        for item in outcome.results:
            ref = item.reference
            meta = _meta(item)
            ev_id = _evidence_id(item)
            kind = "test" if meta is not None and meta.is_test else "production"
            index_lines.append(
                f"{ev_id} | {ref.path} | lines {ref.start_line}-{ref.end_line} | {kind}"
            )
            priority = 50 if item.origin == "lookup" else 20 + int(item.relevance * 10)
            blocks.append(EvidenceBlock(ev_id, item.result.content, priority))
        log_lines = [
            f"[{', '.join(dict.fromkeys(c.evidence_id for c in f.citations)) or 'no evidence'}] "
            + _clean_text(f.statement, 300, self._redactor)
            for f in payload.log_output.findings[:MAX_LOG_FINDINGS_SHOWN]
        ]
        evidence = [
            EvidenceBlock(INDEX_BLOCK_ID, "\n".join(index_lines), 100),
            EvidenceBlock(FACTS_BLOCK_ID, facts.model_dump_json(exclude_none=True), 90),
            EvidenceBlock(LOG_FINDINGS_BLOCK_ID, "\n".join(log_lines) or "none", 80),
            *blocks,
        ]
        categories = ", ".join(c.value for c in payload.classification.categories) or "unknown"
        ids = ", ".join(_evidence_id(r) for r in outcome.results)
        task = (
            f"Investigate how the retrieved code relates to the failure of this job. Failure "
            f"categories: {categories}.\n"
            f"Citable code evidence ids: {ids}.\n"
            "Log evidence ids may be cited with role `context`. They appear in the "
            "`log_findings` block.\n"
            "Return the JSON object now."
        )
        return self._framer.frame(instructions=self._system, evidence=evidence, task=task)

    def _merge(
        self,
        payload: CodeInvestigationInput,
        outcome: RetrievalOutcome,
        framed: FramedPrompt,
        draft: CodeInvestigationDraft,
        det: _Deterministic,
    ) -> tuple[_Deterministic, list[str]]:
        shown = set(framed.included_ids)
        sources: dict[str, _Source] = {
            e.evidence_id: _Source(_normalize_ws(e.content), True)
            for e in outcome.evidence
            if e.evidence_id in shown
        }
        # Log evidence is citable only when the model was shown it: the findings inside the
        # ``log_findings`` limit, and the ID must occur in the prompt (the block may be dropped
        # or cut). Upstream IDs the model never saw are not backed (issue 18.2-A1).
        shown_log = payload.log_output.findings[:MAX_LOG_FINDINGS_SHOWN]
        # With a log evidence view (schema 1.2) the ID must also be backed by an item in it. A
        # fabricated upstream ID is then dropped in every role. Without a view (legacy callers)
        # the check is not possible: orchestration must pass the view.
        backed = _backed_log_ids(payload)
        for ev_id, text in _log_texts(shown_log).items():
            if (backed is None or ev_id in backed) and ev_id in framed.prompt:
                sources.setdefault(ev_id, _Source(text, False))
        guard = _Guard(payload.job.job_id, sources, self._redactor)
        report = guard.check(draft, det.findings, det.relationships)
        notes = list(report.notes)
        if framed.dropped_ids:
            notes.append(
                f"{len(framed.dropped_ids)} retrieved chunk(s) did not fit the prompt and were "
                "not shown to the model."
            )
        if framed.truncated_ids:
            notes.append(
                f"{len(framed.truncated_ids)} chunk(s) were cut to fit the prompt before the "
                "model saw them."
            )
        merged = _Deterministic(
            locations=det.locations,
            relationships=(*det.relationships, *report.relationships),
            findings=(*det.findings, *report.findings),
            mismatches=det.mismatches,
        )
        return merged, notes

    def _degraded(
        self,
        det: _Deterministic,
        status: RetrievalStatus,
        limitations: list[str],
        missing_inputs: tuple[str, ...],
        exc: Exception,
        started: float,
    ) -> AgentOutput[CodeInvestigationOutput]:
        if isinstance(exc, BuildSageError):
            error = exc.to_error_info()
        else:
            logger.warning("code investigation LLM stage failed (%s)", type(exc).__name__)
            error = ErrorInfo(
                code="code_investigation.llm_stage_failed",
                message=f"The LLM stage failed ({type(exc).__name__}).",
                component=AGENT_NAME,
                retryable=False,
            )
        notes = [
            *limitations,
            f"The LLM analysis was not available ({error.code}). The output has deterministic "
            "locations, mismatches, observations and relationships only.",
        ]
        return self._output(
            det, status, AgentStatus.DEGRADED, notes, missing_inputs, error, started
        )

    def _output(
        self,
        det: _Deterministic,
        retrieval_status: RetrievalStatus,
        status: AgentStatus,
        limitations: Sequence[str],
        missing_inputs: tuple[str, ...],
        error: ErrorInfo | None,
        started: float,
        *,
        used_llm: bool = True,
    ) -> AgentOutput[CodeInvestigationOutput]:
        return AgentOutput[CodeInvestigationOutput](
            agent=AGENT_NAME,
            status=status,
            payload=CodeInvestigationOutput(
                relevant_locations=det.locations,
                relationships=det.relationships,
                findings=det.findings,
                mismatches=det.mismatches,
                retrieval_status=retrieval_status,
            ),
            limitations=tuple(limitations),
            missing_inputs=missing_inputs,
            error=error,
            model=self._llm.model_name if used_llm else None,
            prompt_version=PROMPT_VERSION if used_llm else None,
            duration_ms=self._duration_ms(started),
        )
