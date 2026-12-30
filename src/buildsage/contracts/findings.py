"""Claims that agents and the synthesizer produce, and the value types the agent outputs share.

Every claim carries an :class:`EpistemicStatus` and citations. The models accept claims that break
the evidence rules (for example a ``confirmed_observation`` without a supporting citation), because
the deterministic validator must be able to receive such drafts and exclude or downgrade them.
Only structural invariants are enforced here.

Placement note: the synthesis result types (``RootCause``, ``InsufficientEvidence``,
``SynthesisOutput`` and friends) live in this module and are re-exported by
``buildsage.contracts.synthesis``. ``FixRecommendationInput`` needs ``SynthesisOutput`` while
``SynthesisInput`` needs the agent outputs, so defining them side by side would create an import
cycle.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from buildsage.contracts.base import (
    ContractModel,
    EvidenceId,
    GitHubId,
    Identifier,
    LineNumber,
    NonEmptyStr,
    UnitFloat,
)
from buildsage.contracts.enums import (
    CitationRole,
    EpistemicStatus,
    SourceType,
    SupportLevel,
)
from buildsage.contracts.evidence import Citation
from buildsage.contracts.retrieval import KnowledgeDocType


class InvestigationFinding(ContractModel):
    """One labeled claim about a job.

    Attributes:
        finding_id: Unique ID within the investigation.
        job_id: The job the claim is about.
        source: Where the claim comes from (``log``, ``code`` or ``knowledge``).
        statement: The claim in one or two sentences.
        status: ``confirmed_observation``, ``evidence_supported_hypothesis`` or
            ``unverified_possibility``.
        citations: Evidence the claim cites.
        limitations: What the claim does not cover.
        produced_by: Name of the agent or component that produced it.
    """

    finding_id: Identifier
    job_id: GitHubId
    source: SourceType
    statement: NonEmptyStr = Field(max_length=4000)
    status: EpistemicStatus
    citations: tuple[Citation, ...] = ()
    limitations: tuple[str, ...] = ()
    produced_by: NonEmptyStr = Field(max_length=128)


# --------------------------------------------------------------------------- code investigation
class CodeLocation(ContractModel):
    """A relevant location in source or test code.

    Attributes:
        evidence_id: Evidence item that backs the location (addition to the design's field list,
            so a location is never reported without a reference).
        path: Repository-relative path.
        start_line: First line (1-based).
        end_line: Last line (inclusive).
        class_name: Enclosing class, when known.
        method_name: Enclosing method, when known.
        is_test: Whether the location is test code.
        reason: Why the location is relevant.
    """

    evidence_id: EvidenceId
    path: NonEmptyStr = Field(max_length=1024)
    start_line: LineNumber
    end_line: LineNumber
    class_name: str | None = Field(default=None, max_length=512)
    method_name: str | None = Field(default=None, max_length=512)
    is_test: bool
    reason: NonEmptyStr = Field(max_length=1000)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end_line < self.start_line:
            msg = "end_line must be >= start_line"
            raise ValueError(msg)
        return self


class CodeRelationship(ContractModel):
    """An edge between two code elements, with the evidence that shows it."""

    kind: Literal["test_to_subject", "caller_to_callee"]
    from_symbol: NonEmptyStr = Field(max_length=512)
    to_symbol: NonEmptyStr = Field(max_length=512)
    citations: tuple[Citation, ...] = ()


class LocationMismatch(ContractModel):
    """A location named in the logs that is absent from the code index. Never invented."""

    description: NonEmptyStr = Field(max_length=1000)
    path: str | None = Field(default=None, max_length=1024)
    line: LineNumber | None = None
    log_evidence_ids: tuple[EvidenceId, ...] = ()


# --------------------------------------------------------------------------- knowledge retrieval
class KnowledgeItem(ContractModel):
    """A retrieved knowledge excerpt.

    Attributes:
        evidence_id: Evidence item of the excerpt.
        doc_id: Source document or incident ID.
        section: Section or record field.
        doc_type: ``doc`` or ``incident``.
        relevance: Retrieval relevance from 0 to 1.
        excerpt: The retrieved text.
        stated_cause: Cause the document states, if any.
        stated_fix: Fix the document states, if any.
        stated_verification: Verification the document states, if any.
    """

    evidence_id: EvidenceId
    doc_id: NonEmptyStr = Field(max_length=256)
    section: str | None = Field(default=None, max_length=512)
    doc_type: KnowledgeDocType
    relevance: UnitFloat
    excerpt: NonEmptyStr = Field(max_length=100_000)
    stated_cause: str | None = Field(default=None, max_length=2000)
    stated_fix: str | None = Field(default=None, max_length=2000)
    stated_verification: str | None = Field(default=None, max_length=2000)


class CauseGroup(ContractModel):
    """Knowledge items that propose the same cause."""

    group_id: Identifier
    cause: NonEmptyStr = Field(max_length=2000)
    item_evidence_ids: tuple[EvidenceId, ...] = Field(min_length=1)


class KnowledgeConflict(ContractModel):
    """Two cause groups that propose different causes for the same error. Kept, never resolved."""

    group_ids: tuple[Identifier, Identifier]
    reason: NonEmptyStr = Field(max_length=2000)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if self.group_ids[0] == self.group_ids[1]:
            msg = "a conflict needs two different groups"
            raise ValueError(msg)
        return self


# --------------------------------------------------------------------------- fix recommendation
class FixRecommendation(ContractModel):
    """A suggested fix. It is text for humans to review and run. BuildSage never runs it.

    A recommendation is never a ``confirmed_observation``. ``verification_steps`` has at least one
    step (property P21).

    Attributes:
        recommendation_id: Unique ID.
        title: Short title.
        description: What to change.
        rationale: Why this should help.
        status: ``evidence_supported_hypothesis`` or ``unverified_possibility``.
        citations: Evidence the recommendation cites.
        verification_steps: How to check that the fix worked.
        caveats: Known limits.
        addresses_root_cause_id: Root cause this fix addresses, if any.
        risk_notes: Risks of applying the fix.
        no_direct_evidence: ``True`` marks an unverified suggestion with no direct evidence. It is
            only valid with status ``unverified_possibility`` and without a ``supports`` citation.
            It is a label on the claim. It is not a fourth status, and it is unrelated to the
            validator's ``unsupported_conclusion`` outcome, which excludes a claim from the report.
    """

    recommendation_id: Identifier
    title: NonEmptyStr = Field(max_length=300)
    description: NonEmptyStr = Field(max_length=4000)
    rationale: NonEmptyStr = Field(max_length=4000)
    status: EpistemicStatus
    citations: tuple[Citation, ...] = ()
    verification_steps: tuple[NonEmptyStr, ...] = Field(min_length=1)
    caveats: tuple[str, ...] = ()
    addresses_root_cause_id: Identifier | None = None
    risk_notes: tuple[str, ...] = ()
    no_direct_evidence: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.status is EpistemicStatus.CONFIRMED_OBSERVATION:
            msg = "a fix recommendation is never a confirmed_observation"
            raise ValueError(msg)
        if self.no_direct_evidence:
            if self.status is not EpistemicStatus.UNVERIFIED_POSSIBILITY:
                msg = "no_direct_evidence is only valid for an unverified_possibility"
                raise ValueError(msg)
            if any(c.role is CitationRole.SUPPORTS for c in self.citations):
                msg = "a recommendation with no_direct_evidence cannot have a 'supports' citation"
                raise ValueError(msg)
        return self


class AlternativeGroup(ContractModel):
    """Recommendations that stem from conflicting knowledge, presented side by side."""

    group_id: Identifier
    recommendation_ids: tuple[Identifier, ...] = Field(min_length=2)
    reason: NonEmptyStr = Field(max_length=2000)


# --------------------------------------------------------------------------- synthesis results
class RootCause(ContractModel):
    """A root-cause candidate.

    Attributes:
        root_cause_id: Unique ID.
        job_ids: Jobs the cause explains.
        statement: The candidate cause.
        status: Epistemic status. An ``unverified_possibility`` is never presented as a cause.
        support_level: Ordinal support (``none`` for unverified possibilities).
        citations: ``supports`` and ``contradicts`` citations.
        distinguishing_evidence: What would tell this candidate apart from its rivals.
        conflict_group: Shared label for candidates that contradict each other.
    """

    root_cause_id: Identifier
    job_ids: tuple[GitHubId, ...] = Field(min_length=1)
    statement: NonEmptyStr = Field(max_length=4000)
    status: EpistemicStatus
    support_level: SupportLevel
    citations: tuple[Citation, ...] = ()
    distinguishing_evidence: tuple[str, ...] = ()
    conflict_group: Identifier | None = None

    @property
    def contradicting_ids(self) -> tuple[str, ...]:
        """Evidence IDs cited with role ``contradicts``."""
        return tuple(c.evidence_id for c in self.citations if c.role is CitationRole.CONTRADICTS)


class InsufficientEvidence(ContractModel):
    """States that no root cause can be asserted, and what is missing."""

    missing: tuple[NonEmptyStr, ...] = Field(min_length=1)


class JobSynthesis(ContractModel):
    """Synthesis result for one job.

    ``root_causes`` holds every candidate, including ``unverified_possibility`` ones. The validator
    moves those to "possibilities to investigate". When ``insufficient_evidence`` is set, no
    candidate may claim more than an unverified possibility.
    """

    job_id: GitHubId
    root_causes: tuple[RootCause, ...] = ()
    insufficient_evidence: InsufficientEvidence | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.insufficient_evidence is not None and any(
            rc.status is not EpistemicStatus.UNVERIFIED_POSSIBILITY for rc in self.root_causes
        ):
            msg = "with insufficient evidence, candidates can only be unverified possibilities"
            raise ValueError(msg)
        if len({rc.root_cause_id for rc in self.root_causes}) != len(self.root_causes):
            msg = "duplicate root_cause_id"
            raise ValueError(msg)
        return self


class CrossJobLink(ContractModel):
    """A link between jobs that evidence supports (same error signature, or a ``needs`` edge)."""

    job_ids: tuple[GitHubId, ...] = Field(min_length=2)
    reason: NonEmptyStr = Field(max_length=2000)
    evidence_ids: tuple[EvidenceId, ...] = Field(min_length=1)


class RootCauseConflict(ContractModel):
    """Root-cause candidates whose evidence contradicts each other. All are kept."""

    conflict_group: Identifier
    root_cause_ids: tuple[Identifier, ...] = Field(min_length=2)


class SynthesisOutput(ContractModel):
    """Result of root-cause synthesis for a run.

    Attributes:
        per_job: One entry per investigated job.
        cross_job_links: Evidence-based links between jobs.
        conflicts: Groups of contradicting candidates.
        limitations: Notes such as a degraded step.
    """

    per_job: tuple[JobSynthesis, ...] = ()
    cross_job_links: tuple[CrossJobLink, ...] = ()
    conflicts: tuple[RootCauseConflict, ...] = ()
    limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len({j.job_id for j in self.per_job}) != len(self.per_job):
            msg = "duplicate job in per_job"
            raise ValueError(msg)
        known = {rc.root_cause_id for j in self.per_job for rc in j.root_causes}
        for conflict in self.conflicts:
            if not set(conflict.root_cause_ids) <= known:
                msg = "a conflict refers to an unknown root cause"
                raise ValueError(msg)
        return self
