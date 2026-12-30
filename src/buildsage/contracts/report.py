"""Validation summary, investigation report, request and the draft graph state.

The canonical report is JSON (OD-13). Markdown is rendered from it later. The report always has
the eight question sections of the product overview, per-job sections plus a run summary (Q-10),
a partial flag and the list of failed components.

``InvestigationState`` is a **draft** of the graph state (OD-10 is decided in Phase 4). Components
other than the orchestrator must not depend on it.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Self

from pydantic import Field, model_validator

from buildsage.contracts.agents import (
    AgentOutput,
    CodeInvestigationOutput,
    FixRecommendationOutput,
    KnowledgeRetrievalOutput,
    LogAnalysisOutput,
)
from buildsage.contracts.base import (
    AwareDatetime,
    ContractModel,
    EvidenceId,
    GitHubId,
    Identifier,
    NonEmptyStr,
    NonNegativeInt,
)
from buildsage.contracts.enums import (
    EpistemicStatus,
    InvestigationStatus,
    SectionAvailability,
    ValidationOutcome,
)
from buildsage.contracts.evidence import Citation, EvidenceItem
from buildsage.contracts.findings import (
    CrossJobLink,
    FixRecommendation,
    InsufficientEvidence,
    InvestigationFinding,
    RootCause,
    SynthesisOutput,
)
from buildsage.contracts.observability import ErrorInfo, StepRecord
from buildsage.contracts.pipeline import (
    FailedJob,
    FailureClassification,
    MissingLog,
    PipelineLog,
    ProcessedLog,
    RepositoryRef,
    WorkflowRun,
)
from buildsage.contracts.version import SCHEMA_VERSION


# --------------------------------------------------------------------------- request
class InvestigationRequest(ContractModel):
    """A request to investigate one failed workflow run."""

    repository: RepositoryRef
    run_id: GitHubId


# --------------------------------------------------------------------------- validation summary
_STATUS_RANK: Final = {
    EpistemicStatus.UNVERIFIED_POSSIBILITY: 0,
    EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS: 1,
    EpistemicStatus.CONFIRMED_OBSERVATION: 2,
}


class ValidationEntry(ContractModel):
    """What the validator decided about one claim.

    ``final_status`` is ``None`` exactly when the claim was excluded as an
    ``unsupported_conclusion``. The validator only keeps or lowers a status.
    """

    claim_id: Identifier
    claim_kind: str = Field(pattern=r"^(finding|root_cause|fix_recommendation)$")
    outcome: ValidationOutcome
    reason: str = Field(max_length=1000)
    original_status: EpistemicStatus
    final_status: EpistemicStatus | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        excluded = self.outcome is ValidationOutcome.UNSUPPORTED_CONCLUSION
        if excluded != (self.final_status is None):
            msg = "final_status must be None exactly when the claim is excluded"
            raise ValueError(msg)
        if self.final_status is None:
            return self
        original = _STATUS_RANK[self.original_status]
        final = _STATUS_RANK[self.final_status]
        if final > original:
            msg = "the validator never raises a status"
            raise ValueError(msg)
        if self.outcome is ValidationOutcome.DOWNGRADED and final >= original:
            msg = "a downgraded claim must end with a lower status"
            raise ValueError(msg)
        if self.outcome is ValidationOutcome.ACCEPTED and final != original:
            msg = "an accepted claim keeps its status"
            raise ValueError(msg)
        if self.outcome is ValidationOutcome.KEPT_UNVERIFIED and (
            self.final_status is not EpistemicStatus.UNVERIFIED_POSSIBILITY
        ):
            msg = "a kept_unverified claim ends as unverified_possibility"
            raise ValueError(msg)
        return self


def _count(entries: tuple[ValidationEntry, ...], outcome: ValidationOutcome) -> int:
    return sum(1 for e in entries if e.outcome is outcome)


class ValidationSummary(ContractModel):
    """Audit trail of one validation run. The counts must match the entries."""

    entries: tuple[ValidationEntry, ...] = ()
    accepted: NonNegativeInt = 0
    downgraded: NonNegativeInt = 0
    kept_unverified: NonNegativeInt = 0
    unsupported_conclusion: NonNegativeInt = 0

    @classmethod
    def from_entries(cls, entries: tuple[ValidationEntry, ...]) -> ValidationSummary:
        """Build a summary whose counts are derived from ``entries``."""
        return cls(
            entries=entries,
            accepted=_count(entries, ValidationOutcome.ACCEPTED),
            downgraded=_count(entries, ValidationOutcome.DOWNGRADED),
            kept_unverified=_count(entries, ValidationOutcome.KEPT_UNVERIFIED),
            unsupported_conclusion=_count(entries, ValidationOutcome.UNSUPPORTED_CONCLUSION),
        )

    @model_validator(mode="after")
    def _counts_match(self) -> Self:
        actual = (
            self.accepted,
            self.downgraded,
            self.kept_unverified,
            self.unsupported_conclusion,
        )
        expected = tuple(
            _count(self.entries, outcome)
            for outcome in (
                ValidationOutcome.ACCEPTED,
                ValidationOutcome.DOWNGRADED,
                ValidationOutcome.KEPT_UNVERIFIED,
                ValidationOutcome.UNSUPPORTED_CONCLUSION,
            )
        )
        if actual != expected:
            msg = "counts do not match the entries"
            raise ValueError(msg)
        keys = [(e.claim_kind, e.claim_id) for e in self.entries]
        if len(set(keys)) != len(keys):
            msg = "a claim has more than one validation entry"
            raise ValueError(msg)
        return self


class ValidatedClaims(ContractModel):
    """Claims that survived validation, with final statuses. Excluded claims are absent."""

    findings: tuple[InvestigationFinding, ...] = ()
    root_causes: tuple[RootCause, ...] = ()
    fix_recommendations: tuple[FixRecommendation, ...] = ()


# --------------------------------------------------------------------------- report
class ReportSectionKey(StrEnum):
    """The eight fixed report sections, in order (the eight questions of the product overview)."""

    WHAT_FAILED = "what_failed"
    WHERE_FAILED = "where_failed"
    ERROR_DETECTED = "error_detected"
    RELEVANT_CODE = "relevant_code"
    UNDERLYING_CAUSE = "underlying_cause"
    SUPPORTING_EVIDENCE = "supporting_evidence"
    FIX = "fix"
    VERIFICATION = "verification"


SECTION_QUESTIONS: Final[dict[ReportSectionKey, str]] = {
    ReportSectionKey.WHAT_FAILED: "What failed?",
    ReportSectionKey.WHERE_FAILED: "Where did it fail?",
    ReportSectionKey.ERROR_DETECTED: "What error or failure pattern was detected?",
    ReportSectionKey.RELEVANT_CODE: "Which source files or tests are relevant?",
    ReportSectionKey.UNDERLYING_CAUSE: "What could be the underlying cause?",
    ReportSectionKey.SUPPORTING_EVIDENCE: "What evidence supports that explanation?",
    ReportSectionKey.FIX: "What can be done to fix it?",
    ReportSectionKey.VERIFICATION: "How can the fix be verified?",
}
SECTION_ORDER: Final = tuple(ReportSectionKey)


class ReportSection(ContractModel):
    """One answer of the report.

    A section that is not ``answered`` must say what is missing.

    Attributes:
        key: Fixed section key.
        question: The question text for ``key``.
        availability: ``answered``, ``insufficient_evidence`` or ``unavailable_due_to_failure``.
        content: The answer text (untrusted content is rendered in code blocks by the renderer).
        citations: Evidence behind the answer.
        missing: What is missing, required when the section is not ``answered``.
    """

    key: ReportSectionKey
    question: NonEmptyStr
    availability: SectionAvailability
    content: str = Field(default="", max_length=20_000)
    citations: tuple[Citation, ...] = ()
    missing: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.question != SECTION_QUESTIONS[self.key]:
            msg = "question does not match the section key"
            raise ValueError(msg)
        if self.availability is SectionAvailability.ANSWERED:
            if not self.content.strip():
                msg = "an answered section needs content"
                raise ValueError(msg)
        elif not self.missing:
            msg = "a section that is not answered must list what is missing"
            raise ValueError(msg)
        return self


def _check_sections(sections: tuple[ReportSection, ...]) -> None:
    if tuple(s.key for s in sections) != SECTION_ORDER:
        msg = "sections must be exactly the eight fixed keys, in order"
        raise ValueError(msg)


class JobReport(ContractModel):
    """The report part for one failed job (Q-10).

    Findings are grouped by status. Root causes never include an ``unverified_possibility``. Those
    are listed under ``possibilities_to_investigate``. Fixes are in two groups.
    """

    job: FailedJob
    classification: FailureClassification
    missing_log: MissingLog | None = None
    sections: tuple[ReportSection, ...]
    confirmed_observations: tuple[InvestigationFinding, ...] = ()
    hypotheses: tuple[InvestigationFinding, ...] = ()
    unverified_possibilities: tuple[InvestigationFinding, ...] = ()
    root_causes: tuple[RootCause, ...] = ()
    possibilities_to_investigate: tuple[RootCause, ...] = ()
    insufficient_evidence: InsufficientEvidence | None = None
    fixes_evidence_backed: tuple[FixRecommendation, ...] = ()
    fixes_unverified: tuple[FixRecommendation, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_sections(self.sections)
        groups = (
            (self.confirmed_observations, EpistemicStatus.CONFIRMED_OBSERVATION),
            (self.hypotheses, EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS),
            (self.unverified_possibilities, EpistemicStatus.UNVERIFIED_POSSIBILITY),
        )
        for findings, status in groups:
            for finding in findings:
                if finding.status is not status:
                    msg = f"finding {finding.finding_id} is in the wrong status group"
                    raise ValueError(msg)
                if finding.job_id != self.job.job_id:
                    msg = "a finding belongs to a different job"
                    raise ValueError(msg)
        if any(rc.status is EpistemicStatus.UNVERIFIED_POSSIBILITY for rc in self.root_causes):
            msg = "an unverified possibility must not be listed as a root cause"
            raise ValueError(msg)
        if any(
            rc.status is not EpistemicStatus.UNVERIFIED_POSSIBILITY
            for rc in self.possibilities_to_investigate
        ):
            msg = "possibilities_to_investigate holds only unverified possibilities"
            raise ValueError(msg)
        if any(
            f.status is not EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
            for f in self.fixes_evidence_backed
        ):
            msg = "evidence-backed fixes must be evidence_supported_hypothesis"
            raise ValueError(msg)
        if any(
            f.status is not EpistemicStatus.UNVERIFIED_POSSIBILITY for f in self.fixes_unverified
        ):
            msg = "unverified fixes must be unverified_possibility"
            raise ValueError(msg)
        return self

    def citations(self) -> tuple[Citation, ...]:
        """Every citation used in this job's report part."""
        collected: list[Citation] = []
        for section in self.sections:
            collected.extend(section.citations)
        for finding in (
            *self.confirmed_observations,
            *self.hypotheses,
            *self.unverified_possibilities,
        ):
            collected.extend(finding.citations)
        for cause in (*self.root_causes, *self.possibilities_to_investigate):
            collected.extend(cause.citations)
        for fix in (*self.fixes_evidence_backed, *self.fixes_unverified):
            collected.extend(fix.citations)
        return tuple(collected)


class RunSummary(ContractModel):
    """Run-level summary across jobs."""

    summary: str = Field(max_length=4000)
    failed_job_count: NonNegativeInt
    investigated_job_count: NonNegativeInt
    cross_job_links: tuple[CrossJobLink, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.investigated_job_count > self.failed_job_count:
            msg = "investigated_job_count cannot exceed failed_job_count"
            raise ValueError(msg)
        return self


class InvestigationReport(ContractModel):
    """The final report of one investigation.

    Attributes:
        schema_version: Contract version the report was written with.
        investigation_id: The investigation.
        generated_at: When the report was generated.
        run: Run metadata.
        jobs: Per-job parts.
        run_summary: Run-level summary.
        sections: The eight fixed sections for the run.
        partial: ``True`` when any step failed or degraded, or a limit truncated input.
        failed_components: Names of the failed or degraded steps. Non-empty implies ``partial``.
        validation_summary: The validator's audit trail.
        evidence: Resolved evidence used by the report. Every citation must resolve to an item.
        limits_applied: Truncations and budgets that applied.
    """

    schema_version: NonEmptyStr = SCHEMA_VERSION
    investigation_id: NonEmptyStr = Field(max_length=128)
    generated_at: AwareDatetime
    run: WorkflowRun
    jobs: tuple[JobReport, ...] = ()
    run_summary: RunSummary
    sections: tuple[ReportSection, ...]
    partial: bool = False
    failed_components: tuple[NonEmptyStr, ...] = ()
    validation_summary: ValidationSummary = ValidationSummary()
    evidence: tuple[EvidenceItem, ...] = ()
    limits_applied: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.schema_version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
            msg = "incompatible schema major version"
            raise ValueError(msg)
        _check_sections(self.sections)
        if self.failed_components and not self.partial:
            msg = "failed_components requires partial=true"
            raise ValueError(msg)
        known = {e.evidence_id for e in self.evidence}
        if len(known) != len(self.evidence):
            msg = "duplicate evidence in report"
            raise ValueError(msg)
        cited = {c.evidence_id for s in self.sections for c in s.citations}
        for job in self.jobs:
            cited.update(c.evidence_id for c in job.citations())
        if not cited <= known:
            msg = "a citation does not resolve to evidence included in the report"
            raise ValueError(msg)
        if len({j.job.job_id for j in self.jobs}) != len(self.jobs):
            msg = "duplicate job in report"
            raise ValueError(msg)
        return self


# --------------------------------------------------------------------------- draft state
class InvestigationState(ContractModel):
    """DRAFT of the LangGraph state (OD-10 pending). Frozen like every contract.

    Nodes return partial updates. Parallel branches write disjoint keys. ``evidence`` merges as a
    dict (IDs are deterministic, so concurrent writes are identical or disjoint). ``step_records``
    and ``errors`` append. ``step_count`` is checked against ``max_steps``.
    """

    investigation_id: NonEmptyStr = Field(max_length=128)
    request: InvestigationRequest
    status: InvestigationStatus = InvestigationStatus.QUEUED
    run: WorkflowRun | None = None
    jobs: dict[int, FailedJob] = {}
    logs: dict[int, PipelineLog] = {}
    missing_logs: tuple[MissingLog, ...] = ()
    processed: dict[int, ProcessedLog] = {}
    classifications: dict[int, FailureClassification] = {}
    log_analysis: dict[int, AgentOutput[LogAnalysisOutput]] = {}
    code_investigation: dict[int, AgentOutput[CodeInvestigationOutput]] = {}
    knowledge: dict[int, AgentOutput[KnowledgeRetrievalOutput]] = {}
    synthesis: SynthesisOutput | None = None
    fixes: dict[int, AgentOutput[FixRecommendationOutput]] = {}
    validated: ValidatedClaims | None = None
    validation_summary: ValidationSummary | None = None
    report: InvestigationReport | None = None
    evidence: dict[EvidenceId, EvidenceItem] = {}
    step_records: tuple[StepRecord, ...] = ()
    errors: tuple[ErrorInfo, ...] = ()
    step_count: NonNegativeInt = 0

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        for key, item in self.evidence.items():
            if key != item.evidence_id:
                msg = "evidence keys must equal evidence_id"
                raise ValueError(msg)
        return self


__all__ = [
    "SECTION_ORDER",
    "SECTION_QUESTIONS",
    "InvestigationReport",
    "InvestigationRequest",
    "InvestigationState",
    "JobReport",
    "ReportSection",
    "ReportSectionKey",
    "RunSummary",
    "ValidatedClaims",
    "ValidationEntry",
    "ValidationSummary",
]
