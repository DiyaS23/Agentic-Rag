"""Log Analysis Agent (task 14.2, FR-11).

Flow of :meth:`LogAnalysisAgent.run`:

1. ``prepare`` (14.1) selects segments, extracts facts and builds deterministic findings.
2. The LLM drafts findings through ``PromptFramer`` into a LOCAL draft schema. Segment text reaches
   the model only inside framed data blocks.
3. A deterministic guard turns the draft into contract findings. It enforces the citation
   whitelist (the segments shown to the model), verifies excerpts against the segment text,
   downgrades statuses and never raises one, and bounds all free text.
4. The result is merged with the deterministic findings. ``LogFacts`` always comes from ``prepare``.

When the LLM stage fails, the output is ``degraded`` and holds the deterministic part. ``failed``
is returned only when the deterministic part itself fails. ``run`` never raises.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from buildsage.agents.log_analysis.prepare import PreparedLogAnalysis, prepare
from buildsage.common.errors import BuildSageError
from buildsage.common.prompting import EvidenceBlock, FramedPrompt, PromptFramer
from buildsage.common.redaction import Redactor
from buildsage.contracts.agents import AgentInput, AgentOutput, LogAnalysisInput, LogAnalysisOutput
from buildsage.contracts.enums import AgentStatus, CitationRole, EpistemicStatus, SourceType
from buildsage.contracts.evidence import Citation
from buildsage.contracts.findings import InvestigationFinding
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import LogSegment
from buildsage.contracts.protocols import LLMClient

logger = logging.getLogger(__name__)

AGENT_NAME: Final = "log_analysis"
PROMPT_VERSION: Final = "log_analysis/v1"
PRODUCED_BY_LLM: Final = "log_analysis.llm"

#: Share of the input's context budget that segment selection may use. The rest is for the
#: instructions, the facts block and the model output.
SEGMENT_BUDGET_SHARE: Final = 0.6
MAX_LLM_FINDINGS: Final = 10
MAX_CITATIONS: Final = 5
MAX_FINDING_LIMITATIONS: Final = 3
MAX_MISSING_INFO: Final = 10
MAX_STATEMENT_CHARS: Final = 1000
MAX_NOTE_CHARS: Final = 500
MAX_EXCERPT_CHARS: Final = 1000
FACTS_BLOCK_ID: Final = "log_facts"

_CONTROL: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


# ------------------------------------------------------------------------------- draft schema
class DraftCitation(BaseModel):
    """A citation as the LLM wrote it. Not trusted until the guard has checked it."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str
    role: CitationRole
    observed_excerpt: str | None = None


class DraftFinding(BaseModel):
    """A finding as the LLM wrote it."""

    model_config = ConfigDict(extra="ignore")

    statement: str
    status: EpistemicStatus
    citations: list[DraftCitation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class LogAnalysisDraft(BaseModel):
    """The structure the LLM must fill. The guard turns it into contract findings."""

    model_config = ConfigDict(extra="ignore")

    findings: list[DraftFinding] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------------------------ helpers
def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _clean_text(text: str, limit: int, redactor: Redactor) -> str:
    cleaned = _normalize_ws(_CONTROL.sub(" ", text))
    return redactor.redact_text(cleaned)[:limit].strip()


def load_prompt(version: str = "v1") -> str:
    """Read a versioned system prompt from the package data."""
    resource = resources.files("buildsage.agents.log_analysis").joinpath("prompts", f"{version}.md")
    return resource.read_text(encoding="utf-8")


@dataclass(slots=True)
class _GuardReport:
    """Counters and notes that the guard collects while it checks a draft."""

    findings: list[InvestigationFinding] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class _Guard:
    """Deterministic checks between the LLM draft and the contract output."""

    def __init__(self, job_id: int, segments: Sequence[LogSegment], redactor: Redactor) -> None:
        self._job_id = job_id
        self._text = {s.segment_id: _normalize_ws(s.text) for s in segments}
        self._redactor = redactor

    def check(
        self, draft: LogAnalysisDraft, existing: Sequence[InvestigationFinding]
    ) -> _GuardReport:
        report = _GuardReport()
        seen = {self._key(f) for f in existing}
        dropped_citations = 0
        unverified_excerpts = 0
        downgraded = 0
        dropped_findings = 0
        duplicates = 0
        if len(draft.findings) > MAX_LLM_FINDINGS:
            report.notes.append(
                f"{len(draft.findings) - MAX_LLM_FINDINGS} LLM finding(s) beyond the limit "
                f"of {MAX_LLM_FINDINGS} were ignored."
            )
        for item in draft.findings[:MAX_LLM_FINDINGS]:
            statement = _clean_text(item.statement, MAX_STATEMENT_CHARS, self._redactor)
            citations, bad_ids, bad_excerpts = self._citations(item.citations)
            dropped_citations += bad_ids
            unverified_excerpts += bad_excerpts
            if not statement or not citations:
                dropped_findings += 1
                continue
            status, note = self._status(item.status, citations)
            limitations = [
                t
                for t in (
                    _clean_text(x, MAX_NOTE_CHARS, self._redactor)
                    for x in item.limitations[:MAX_FINDING_LIMITATIONS]
                )
                if t
            ]
            if note:
                downgraded += 1
                limitations.append(note)
            finding = InvestigationFinding(
                finding_id=f"log.llm.{self._job_id}.{len(report.findings) + 1}",
                job_id=self._job_id,
                source=SourceType.LOG,
                statement=statement,
                status=status,
                citations=citations,
                limitations=tuple(limitations),
                produced_by=PRODUCED_BY_LLM,
            )
            key = self._key(finding)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            report.findings.append(finding)
        for text in draft.missing_information[:MAX_MISSING_INFO]:
            cleaned = _clean_text(text, MAX_NOTE_CHARS, self._redactor)
            if cleaned and cleaned not in report.missing_information:
                report.missing_information.append(cleaned)
        for count, message in (
            (dropped_citations, "citation(s) to evidence that was not shown to the model"),
            (unverified_excerpts, "excerpt(s) that do not occur in the cited segment"),
            (downgraded, "finding(s) downgraded because their excerpt could not be verified"),
            (dropped_findings, "LLM finding(s) dropped because no valid citation remained"),
            (duplicates, "duplicate LLM finding(s) removed"),
        ):
            if count:
                report.notes.append(f"Guard: {count} {message}.")
        return report

    def _citations(self, drafts: Sequence[DraftCitation]) -> tuple[tuple[Citation, ...], int, int]:
        out: list[Citation] = []
        seen: set[tuple[str, str, str | None]] = set()
        bad_ids = 0
        bad_excerpts = 0
        for cit in drafts:
            text = self._text.get(cit.evidence_id)
            if text is None:
                bad_ids += 1
                continue
            excerpt = self._excerpt(cit.observed_excerpt, text)
            if cit.observed_excerpt and excerpt is None:
                bad_excerpts += 1
            key = (cit.evidence_id, cit.role.value, excerpt)
            if key in seen or len(out) >= MAX_CITATIONS:
                continue
            seen.add(key)
            out.append(
                Citation(evidence_id=cit.evidence_id, role=cit.role, observed_excerpt=excerpt)
            )
        return tuple(out), bad_ids, bad_excerpts

    @staticmethod
    def _excerpt(excerpt: str | None, segment_text: str) -> str | None:
        """Return the excerpt when it occurs in the segment text (whitespace normalized)."""
        if not excerpt:
            return None
        cut = _normalize_ws(excerpt[:MAX_EXCERPT_CHARS])
        if cut and cut in segment_text:
            return cut
        return None

    @staticmethod
    def _status(
        requested: EpistemicStatus, citations: Sequence[Citation]
    ) -> tuple[EpistemicStatus, str | None]:
        """Final status. A status is only ever lowered."""
        supports = [c for c in citations if c.role is CitationRole.SUPPORTS]
        verified = any(c.observed_excerpt for c in supports)
        if requested is EpistemicStatus.CONFIRMED_OBSERVATION:
            if verified:
                return EpistemicStatus.CONFIRMED_OBSERVATION, None
            lowered = (
                EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
                if supports
                else EpistemicStatus.UNVERIFIED_POSSIBILITY
            )
            return lowered, (
                f"Downgraded from confirmed_observation to {lowered.value}: no excerpt that "
                "occurs in the cited log segment."
            )
        if requested is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS and not supports:
            return EpistemicStatus.UNVERIFIED_POSSIBILITY, (
                "Downgraded from evidence_supported_hypothesis to unverified_possibility: "
                "no supporting citation."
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


# ------------------------------------------------------------------------------------- agent
class LogAnalysisAgent:
    """Analyzes the log of one failed job. ``run`` never raises.

    Args:
        llm: The LLM client.
        framer: Frames untrusted segment text into data blocks inside the prompt budget.
        segment_budget: Token budget for the selected segments. Defaults to a share of the
            input's ``context_budget``.
        timeout_s: Per-call LLM timeout. ``None`` uses the client default.
        max_tokens: Output token limit. ``None`` uses the client default.
        clock: Monotonic clock in seconds (injected by tests).
        redactor: Cleans LLM free text.
    """

    def __init__(
        self,
        llm: LLMClient,
        framer: PromptFramer,
        *,
        segment_budget: int | None = None,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        redactor: Redactor | None = None,
    ) -> None:
        if segment_budget is not None and segment_budget < 0:
            msg = "segment_budget must not be negative"
            raise ValueError(msg)
        self._llm = llm
        self._framer = framer
        self._segment_budget = segment_budget
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._clock = clock
        self._redactor = redactor if redactor is not None else Redactor()
        self._system = load_prompt("v1")

    # ---------------------------------------------------------------------------------- public
    def run(self, agent_input: AgentInput[LogAnalysisInput]) -> AgentOutput[LogAnalysisOutput]:
        """Analyze one job. Always returns a valid ``AgentOutput``."""
        started = self._clock()
        try:
            return self._run(agent_input, started)
        except Exception as exc:  # the agent contract: never raise into the caller
            logger.warning("log analysis failed (%s)", type(exc).__name__)
            return self._failed(started, exc)

    # -------------------------------------------------------------------------------- internals
    def _duration_ms(self, started: float) -> int:
        return max(0, int((self._clock() - started) * 1000))

    def _failed(self, started: float, exc: Exception) -> AgentOutput[LogAnalysisOutput]:
        error = (
            exc.to_error_info()
            if isinstance(exc, BuildSageError)
            else ErrorInfo(
                code="log_analysis.failed",
                message=f"Deterministic log preparation failed ({type(exc).__name__}).",
                component=AGENT_NAME,
                retryable=False,
            )
        )
        return AgentOutput[LogAnalysisOutput](
            agent=AGENT_NAME,
            status=AgentStatus.FAILED,
            error=error,
            duration_ms=self._duration_ms(started),
        )

    def _run(
        self, agent_input: AgentInput[LogAnalysisInput], started: float
    ) -> AgentOutput[LogAnalysisOutput]:
        payload = agent_input.payload
        budget = (
            self._segment_budget
            if self._segment_budget is not None
            else int(agent_input.context_budget * SEGMENT_BUDGET_SHARE)
        )
        prepared = prepare(payload, budget=budget)
        limitations: list[str] = []
        missing_inputs: tuple[str, ...] = ()
        if not payload.segments:
            missing_inputs = ("log_segments",)
        if prepared.dropped_segment_ids:
            limitations.append(
                f"{len(prepared.dropped_segment_ids)} log segment(s) were left out to fit the "
                "context budget."
            )
        base = LogAnalysisOutput(
            findings=prepared.findings,
            extracted=prepared.facts,
            missing_information=prepared.missing_information,
        )
        if not prepared.selected_segments:
            limitations.append("No log segments were selected, so the LLM was not called.")
            return self._output(
                base, AgentStatus.OK, limitations, missing_inputs, None, started, used_llm=False
            )

        try:
            framed = self._frame(payload, prepared)
            draft = self._llm.generate_structured(
                system=framed.system,
                prompt=framed.prompt,
                schema=LogAnalysisDraft,
                timeout_s=self._timeout_s,
                max_tokens=self._max_tokens,
            )
            merged, notes = self._merge(payload, prepared, framed, draft)
        except Exception as exc:  # LLM or guard failure: keep the deterministic part
            return self._degraded(base, limitations, missing_inputs, exc, started)
        return self._output(
            merged, AgentStatus.OK, [*limitations, *notes], missing_inputs, None, started
        )

    def _frame(self, payload: LogAnalysisInput, prepared: PreparedLogAnalysis) -> FramedPrompt:
        evidence = [
            EvidenceBlock(FACTS_BLOCK_ID, prepared.facts.model_dump_json(exclude_none=True), 100),
            *(EvidenceBlock(s.segment_id, s.text, 10) for s in prepared.selected_segments),
        ]
        categories = ", ".join(c.value for c in payload.classification.categories) or "unknown"
        ids = ", ".join(s.segment_id for s in prepared.selected_segments)
        missing = "\n".join(f"- {m}" for m in prepared.missing_information) or "- none"
        task = (
            f"Analyze the failure of this job. Failure categories: {categories}.\n"
            f"Citable evidence ids: {ids}.\n"
            "Facts already known are in the `log_facts` block, so do not restate them as new "
            "findings. Information that was not found by pattern matching:\n"
            f"{missing}\n"
            "Return the JSON object now."
        )
        return self._framer.frame(instructions=self._system, evidence=evidence, task=task)

    def _merge(
        self,
        payload: LogAnalysisInput,
        prepared: PreparedLogAnalysis,
        framed: FramedPrompt,
        draft: LogAnalysisDraft,
    ) -> tuple[LogAnalysisOutput, list[str]]:
        shown = set(framed.included_ids)
        segments = [s for s in prepared.selected_segments if s.segment_id in shown]
        guard = _Guard(payload.job.job_id, segments, self._redactor)
        report = guard.check(draft, prepared.findings)
        notes = list(report.notes)
        if framed.dropped_ids:
            notes.append(
                f"{len(framed.dropped_ids)} selected segment(s) did not fit the prompt and were "
                "not shown to the model."
            )
        if framed.truncated_ids:
            notes.append(
                f"{len(framed.truncated_ids)} segment(s) were cut to fit the prompt before "
                "the model saw them."
            )
        missing = list(prepared.missing_information)
        missing.extend(m for m in report.missing_information if m not in missing)
        output = LogAnalysisOutput(
            findings=(*prepared.findings, *report.findings),
            extracted=prepared.facts,
            missing_information=tuple(missing),
        )
        return output, notes

    def _degraded(
        self,
        base: LogAnalysisOutput,
        limitations: list[str],
        missing_inputs: tuple[str, ...],
        exc: Exception,
        started: float,
    ) -> AgentOutput[LogAnalysisOutput]:
        if isinstance(exc, BuildSageError):
            error = exc.to_error_info()
        else:
            logger.warning("log analysis LLM stage failed (%s)", type(exc).__name__)
            error = ErrorInfo(
                code="log_analysis.llm_stage_failed",
                message=f"The LLM stage failed ({type(exc).__name__}).",
                component=AGENT_NAME,
                retryable=False,
            )
        notes = [
            *limitations,
            f"The LLM analysis was not available ({error.code}). The output has deterministic "
            "facts and observations only.",
        ]
        return self._output(base, AgentStatus.DEGRADED, notes, missing_inputs, error, started)

    def _output(
        self,
        payload: LogAnalysisOutput,
        status: AgentStatus,
        limitations: Sequence[str],
        missing_inputs: tuple[str, ...],
        error: ErrorInfo | None,
        started: float,
        *,
        used_llm: bool = True,
    ) -> AgentOutput[LogAnalysisOutput]:
        return AgentOutput[LogAnalysisOutput](
            agent=AGENT_NAME,
            status=status,
            payload=payload,
            limitations=tuple(limitations),
            missing_inputs=missing_inputs,
            error=error,
            model=self._llm.model_name if used_llm else None,
            prompt_version=PROMPT_VERSION if used_llm else None,
            duration_ms=self._duration_ms(started),
        )
