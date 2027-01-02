"""Agent envelopes and the input and output contracts of the four agents.

Every agent has the same shape: ``AgentInput[T] -> AgentOutput[U]``. An agent never raises into
the graph. Failure is an ``AgentOutput`` with ``status='failed'`` and an ``ErrorInfo``.

Independence: a complete ``FixRecommendationInput`` can be built from these schemas alone (see
``buildsage.contracts.testing.factories``). Developer B does not need any of Developer A's code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from buildsage.contracts.base import (
    CommitSha,
    ContractModel,
    GitHubId,
    NonEmptyStr,
    NonNegativeInt,
)
from buildsage.contracts.enums import AgentStatus, EpistemicStatus, RetrievalStatus, SourceType
from buildsage.contracts.evidence import CodeRef, EvidenceItem
from buildsage.contracts.findings import (
    AlternativeGroup,
    CauseGroup,
    CodeLocation,
    CodeRelationship,
    FixRecommendation,
    InvestigationFinding,
    KnowledgeConflict,
    KnowledgeItem,
    LocationMismatch,
    SynthesisOutput,
)
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import (
    FailedJob,
    FailureClassification,
    LogFacts,
    LogSegment,
    RepositoryRef,
    WorkflowRun,
)

FixInputName = Literal["log_output", "code_output", "knowledge_output", "root_causes"]
"""Names of the optional inputs of ``FixRecommendationInput`` (used in ``missing_inputs``)."""
FIX_INPUT_NAMES: tuple[FixInputName, ...] = (
    "log_output",
    "code_output",
    "knowledge_output",
    "root_causes",
)


# ---- envelopes
class AgentInput[T: BaseModel](ContractModel):
    """Envelope around an agent's typed payload.

    Attributes:
        investigation_id: The investigation the call belongs to.
        job_id: The job being analyzed, or ``None`` for run-level work.
        payload: The agent-specific input model.
        context_budget: Prompt tokens the agent may use (see ``Settings.prompt_token_budget``).
    """

    investigation_id: NonEmptyStr = Field(max_length=128)
    job_id: GitHubId | None = None
    payload: T
    context_budget: int = Field(ge=1)


class AgentOutput[U: BaseModel](ContractModel):
    """Envelope around an agent's typed result.

    Rules: ``failed`` carries an ``error`` and no payload. ``ok`` carries a payload and no error.
    ``degraded`` carries a payload (deterministic fallback) and may carry an error note.

    Attributes:
        agent: Agent name, for example ``"log_analysis"``.
        status: ``ok``, ``degraded`` or ``failed``.
        payload: The agent-specific output model.
        limitations: What the output does not cover.
        missing_inputs: Inputs that were absent.
        error: Typed error, required when the status is ``failed``.
        model: LLM model name used, if any.
        prompt_version: Version of the prompt used, if any.
        duration_ms: Wall-clock duration.
    """

    agent: NonEmptyStr = Field(max_length=128)
    status: AgentStatus
    payload: U | None = None
    limitations: tuple[str, ...] = ()
    missing_inputs: tuple[str, ...] = ()
    error: ErrorInfo | None = None
    model: str | None = Field(default=None, max_length=256)
    prompt_version: str | None = Field(default=None, max_length=64)
    duration_ms: NonNegativeInt = 0

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.status is AgentStatus.FAILED:
            if self.error is None:
                msg = "a failed output must carry an ErrorInfo"
                raise ValueError(msg)
            if self.payload is not None:
                msg = "a failed output carries no payload"
                raise ValueError(msg)
        else:
            if self.payload is None:
                msg = f"a '{self.status.value}' output needs a payload"
                raise ValueError(msg)
            if self.status is AgentStatus.OK and self.error is not None:
                msg = "an 'ok' output carries no error"
                raise ValueError(msg)
        return self


def _unique(values: list[str], what: str) -> None:
    if len(set(values)) != len(values):
        msg = f"duplicate {what}"
        raise ValueError(msg)


def _check_source(findings: tuple[InvestigationFinding, ...], source: SourceType) -> None:
    _unique([f.finding_id for f in findings], "finding_id")
    if any(f.source is not source for f in findings):
        msg = f"every finding of this agent must have source '{source.value}'"
        raise ValueError(msg)


# ---- log analysis (A)
class LogAnalysisInput(ContractModel):
    """Input of the Log Analysis Agent: one failed job and its redacted segments."""

    job: FailedJob
    classification: FailureClassification
    segments: tuple[LogSegment, ...] = ()
    run: WorkflowRun

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.classification.job_id != self.job.job_id:
            msg = "classification belongs to a different job"
            raise ValueError(msg)
        if self.job.run_id != self.run.run_id:
            msg = "job belongs to a different run"
            raise ValueError(msg)
        if any(s.job_id != self.job.job_id for s in self.segments):
            msg = "a segment belongs to a different job"
            raise ValueError(msg)
        return self


class LogAnalysisOutput(ContractModel):
    """Output of the Log Analysis Agent."""

    findings: tuple[InvestigationFinding, ...] = ()
    extracted: LogFacts = LogFacts()
    missing_information: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_source(self.findings, SourceType.LOG)
        return self


# ---- code investigation (A)
class CodeInvestigationInput(ContractModel):
    """Input of the Code Investigation Agent. The retriever is injected, not passed here.

    Attributes:
        evidence_view: Optional (schema 1.2). The registered LOG evidence items that
            ``log_output`` refers to. When non-empty, the agent cites only log IDs that are in
            this view and drops every other log ID in every role. When empty (legacy callers),
            the agent cannot tell a registered log ID from a fabricated one. Orchestration
            passes the view. Only log-source items are allowed and IDs are unique.
    """

    job: FailedJob
    classification: FailureClassification
    log_output: LogAnalysisOutput
    repository: RepositoryRef
    commit_sha: CommitSha
    evidence_view: tuple[EvidenceItem, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.classification.job_id != self.job.job_id:
            msg = "classification belongs to a different job"
            raise ValueError(msg)
        _unique([e.evidence_id for e in self.evidence_view], "evidence_id in evidence_view")
        if any(e.source_type is not SourceType.LOG for e in self.evidence_view):
            msg = "evidence_view of the code investigation input may hold log evidence only"
            raise ValueError(msg)
        return self


class CodeInvestigationOutput(ContractModel):
    """Output of the Code Investigation Agent."""

    relevant_locations: tuple[CodeLocation, ...] = ()
    relationships: tuple[CodeRelationship, ...] = ()
    findings: tuple[InvestigationFinding, ...] = ()
    mismatches: tuple[LocationMismatch, ...] = ()
    retrieval_status: RetrievalStatus

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_source(self.findings, SourceType.CODE)
        return self

    def location_problems(self, registry: Mapping[str, EvidenceItem]) -> tuple[str, ...]:
        """List every way a reported location fails to match a valid evidence record.

        A location is valid when its ``evidence_id`` is in ``registry``, the item is code
        evidence, its file path equals the location's path, and the location's line range lies
        inside the range of the cited reference. A model cannot check this alone because it does
        not see the registry, so the evidence validator and the agent guard call this method.

        Args:
            registry: Evidence items by ID (the agent's view of the registry).

        Returns:
            One message per problem. Empty when every location is backed by valid evidence.
        """
        problems: list[str] = []
        for index, loc in enumerate(self.relevant_locations):
            item = registry.get(loc.evidence_id)
            if item is None:
                problems.append(f"location {index} cites unknown evidence {loc.evidence_id}")
                continue
            ref = item.reference
            if not isinstance(ref, CodeRef):
                problems.append(f"location {index} cites evidence that is not code")
                continue
            if ref.path != loc.path:
                problems.append(f"location {index} path differs from its evidence reference")
            if loc.start_line < ref.start_line or loc.end_line > ref.end_line:
                problems.append(f"location {index} lines lie outside its evidence reference")
        return tuple(problems)


# ---- knowledge retrieval (B)
class KnowledgeRetrievalInput(ContractModel):
    """Input of the Knowledge Retrieval Agent. No code output is needed."""

    job: FailedJob
    classification: FailureClassification
    log_facts: LogFacts
    log_findings_summary: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.classification.job_id != self.job.job_id:
            msg = "classification belongs to a different job"
            raise ValueError(msg)
        return self


class KnowledgeRetrievalOutput(ContractModel):
    """Output of the Knowledge Retrieval Agent. Conflicts are reported, never resolved."""

    items: tuple[KnowledgeItem, ...] = ()
    cause_groups: tuple[CauseGroup, ...] = ()
    conflicts: tuple[KnowledgeConflict, ...] = ()
    findings: tuple[InvestigationFinding, ...] = ()
    retrieval_status: tuple[RetrievalStatus, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_source(self.findings, SourceType.KNOWLEDGE)
        item_ids = {i.evidence_id for i in self.items}
        _unique([i.evidence_id for i in self.items], "item evidence_id")
        _unique([g.group_id for g in self.cause_groups], "group_id")
        group_ids = {g.group_id for g in self.cause_groups}
        for group in self.cause_groups:
            if not set(group.item_evidence_ids) <= item_ids:
                msg = "a cause group refers to an unknown item"
                raise ValueError(msg)
        for conflict in self.conflicts:
            if not set(conflict.group_ids) <= group_ids:
                msg = "a conflict refers to an unknown group"
                raise ValueError(msg)
        return self


# ---- fix recommendation (B)
class FixRecommendationInput(ContractModel):
    """Input of the Fix Recommendation Agent.

    Only ``classification`` is required. Every other input may be absent (Q-3): the agent lists
    the absent ones in ``missing_inputs`` and still returns a valid output.

    Attributes:
        classification: The job's classification.
        log_output: Log analysis result, if available.
        code_output: Code investigation result, if available.
        knowledge_output: Knowledge retrieval result, if available.
        root_causes: Synthesis result, if available.
        evidence_view: The registry entries the inputs refer to. The agent may cite only these.
    """

    classification: FailureClassification
    log_output: LogAnalysisOutput | None = None
    code_output: CodeInvestigationOutput | None = None
    knowledge_output: KnowledgeRetrievalOutput | None = None
    root_causes: SynthesisOutput | None = None
    evidence_view: tuple[EvidenceItem, ...] = ()

    @model_validator(mode="after")
    def _unique_evidence(self) -> Self:
        _unique([e.evidence_id for e in self.evidence_view], "evidence_id in evidence_view")
        return self

    def absent_inputs(self) -> tuple[FixInputName, ...]:
        """Names of the optional inputs that are ``None``, in a fixed order."""
        return tuple(name for name in FIX_INPUT_NAMES if getattr(self, name) is None)


class FixRecommendationOutput(ContractModel):
    """Output of the Fix Recommendation Agent (after the deterministic guard).

    Attributes:
        evidence_backed: Recommendations with status ``evidence_supported_hypothesis`` and at least
            one ``supports`` citation.
        unverified: Recommendations with status ``unverified_possibility`` and
            ``no_direct_evidence`` set.
        alternatives: Groups of recommendations that stem from conflicting knowledge.
        missing_inputs: The optional inputs that were absent.
        insufficient_evidence: ``True`` when the evidence cannot support a recommendation.
        evidence_needed: What would be needed, when ``insufficient_evidence`` is ``True``.
    """

    evidence_backed: tuple[FixRecommendation, ...] = ()
    unverified: tuple[FixRecommendation, ...] = ()
    alternatives: tuple[AlternativeGroup, ...] = ()
    missing_inputs: tuple[FixInputName, ...] = ()
    insufficient_evidence: bool = False
    evidence_needed: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        for rec in self.evidence_backed:
            if rec.status is not EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS:
                msg = "evidence_backed recommendations must be evidence_supported_hypothesis"
                raise ValueError(msg)
            if not any(c.role.value == "supports" for c in rec.citations):
                msg = "an evidence_backed recommendation needs a 'supports' citation"
                raise ValueError(msg)
        for rec in self.unverified:
            if rec.status is not EpistemicStatus.UNVERIFIED_POSSIBILITY:
                msg = "unverified recommendations must be unverified_possibility"
                raise ValueError(msg)
            if not rec.no_direct_evidence:
                msg = "an unverified recommendation must set no_direct_evidence"
                raise ValueError(msg)
        ids = [r.recommendation_id for r in (*self.evidence_backed, *self.unverified)]
        _unique(ids, "recommendation_id")
        for group in self.alternatives:
            if not set(group.recommendation_ids) <= set(ids):
                msg = "an alternative group refers to an unknown recommendation"
                raise ValueError(msg)
        if self.insufficient_evidence and not self.evidence_needed:
            msg = "insufficient_evidence needs a non-empty evidence_needed"
            raise ValueError(msg)
        if self.insufficient_evidence and self.evidence_backed:
            msg = "insufficient_evidence cannot be combined with evidence_backed recommendations"
            raise ValueError(msg)
        _unique(list(self.missing_inputs), "missing_inputs entry")
        return self
