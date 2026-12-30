"""Pipeline contracts: repository, run, job, log, segment, classification and extracted facts.

Drafted by Developer A, reviewed by Developer B. Developer B's agents consume
``FailureClassification`` and ``LogFacts`` as fixtures, so these models carry no behavior that
depends on Developer A's implementation.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Literal, Self

from pydantic import Field, model_validator

from buildsage.contracts.base import (
    AwareDatetime,
    CommitSha,
    ContractModel,
    EvidenceId,
    GitHubId,
    HttpsUrl,
    LineNumber,
    NonEmptyStr,
    NonNegativeInt,
    RepositoryFullName,
    Sha256Hex,
)
from buildsage.contracts.enums import ClassificationOutcome, FailureCategory, SupportLevel
from buildsage.contracts.evidence import (
    EvidenceItem,
    LogRef,
    derive_evidence_id,
)


class RepositoryRef(ContractModel):
    """A validated GitHub repository identity.

    Attributes:
        owner: Account name (1 to 39 letters, digits or hyphens).
        name: Repository name (1 to 100 letters, digits, ``.``, ``_`` or ``-``).
        full_name: ``owner/name``. Must match ``owner`` and ``name``.
    """

    owner: NonEmptyStr = Field(pattern=r"^[A-Za-z0-9-]{1,39}$")
    name: NonEmptyStr = Field(pattern=r"^[A-Za-z0-9._-]{1,100}$")
    full_name: RepositoryFullName

    @classmethod
    def parse(cls, full_name: str) -> RepositoryRef:
        """Build a reference from an ``owner/name`` string.

        Raises:
            pydantic.ValidationError: ``full_name`` is not a valid repository identifier.
        """
        owner, _, name = full_name.partition("/")
        return cls(owner=owner, name=name, full_name=full_name)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.full_name != f"{self.owner}/{self.name}":
            msg = "full_name must equal owner/name"
            raise ValueError(msg)
        return self


class WorkflowRun(ContractModel):
    """Workflow run metadata (FR-02.2)."""

    run_id: GitHubId
    repository: RepositoryRef
    workflow_name: str = Field(max_length=256)
    branch: str | None = Field(default=None, max_length=256)
    head_sha: CommitSha
    event: NonEmptyStr = Field(max_length=64)
    status: NonEmptyStr = Field(max_length=64)
    conclusion: str | None = Field(default=None, max_length=64)
    created_at: AwareDatetime
    updated_at: AwareDatetime
    html_url: HttpsUrl
    run_attempt: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.updated_at < self.created_at:
            msg = "updated_at must not be earlier than created_at"
            raise ValueError(msg)
        return self


class JobStep(ContractModel):
    """One step of a workflow job, with its own status and conclusion."""

    name: NonEmptyStr = Field(max_length=256)
    number: int = Field(ge=1)
    status: NonEmptyStr = Field(max_length=64)
    conclusion: str | None = Field(default=None, max_length=64)


class WorkflowJob(ContractModel):
    """A job of a workflow run, whatever its outcome (success, failure, cancelled, skipped, ...).

    This is what ``GitHubClient.list_jobs`` returns. The job collector keeps the jobs whose
    ``conclusion`` indicates failure (see ``is_failure``) and turns each into a
    :class:`FailedJob` with :meth:`FailedJob.from_workflow_job`.

    Attributes:
        job_id: GitHub job ID.
        run_id: The workflow run the job belongs to.
        name: Job name.
        status: GitHub status, for example ``queued``, ``in_progress`` or ``completed``.
        conclusion: GitHub conclusion, for example ``success``, ``failure``, ``cancelled`` or
            ``skipped``. ``None`` while the job has not completed.
        started_at: When the job started, if it did.
        completed_at: When the job completed, if it did.
        steps: The job's steps with their own statuses and conclusions.
        html_url: Link to the job in the GitHub UI.
    """

    job_id: GitHubId
    run_id: GitHubId
    name: NonEmptyStr = Field(max_length=256)
    status: NonEmptyStr = Field(max_length=64)
    conclusion: str | None = Field(default=None, max_length=64)
    started_at: AwareDatetime | None = None
    completed_at: AwareDatetime | None = None
    steps: tuple[JobStep, ...] = ()
    html_url: HttpsUrl

    @property
    def is_failure(self) -> bool:
        """Whether the job's conclusion is ``failure``."""
        return self.conclusion == "failure"

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.started_at and self.completed_at and self.completed_at < self.started_at:
            msg = "completed_at must not be earlier than started_at"
            raise ValueError(msg)
        return self


class FailedStep(ContractModel):
    """A failed step inside a job."""

    name: NonEmptyStr = Field(max_length=256)
    number: int = Field(ge=1)


class FailedJob(ContractModel):
    """A job that failed, with its failed steps. Its conclusion is always ``failure``.

    Build it from a :class:`WorkflowJob` with :meth:`from_workflow_job`. A successful, cancelled
    or skipped job is never a ``FailedJob``.
    """

    job_id: GitHubId
    run_id: GitHubId
    name: NonEmptyStr = Field(max_length=256)
    conclusion: Literal["failure"] = "failure"
    started_at: AwareDatetime | None = None
    completed_at: AwareDatetime | None = None
    failed_steps: tuple[FailedStep, ...] = ()
    html_url: HttpsUrl

    @classmethod
    def from_workflow_job(cls, job: WorkflowJob) -> FailedJob:
        """Create the failed-job record of a workflow job.

        Raises:
            ValueError: The job's conclusion is not ``failure``.
        """
        if not job.is_failure:
            msg = f"job {job.job_id} did not fail (conclusion: {job.conclusion})"
            raise ValueError(msg)
        return cls(
            job_id=job.job_id,
            run_id=job.run_id,
            name=job.name,
            started_at=job.started_at,
            completed_at=job.completed_at,
            failed_steps=tuple(
                FailedStep(name=s.name, number=s.number)
                for s in job.steps
                if s.conclusion == "failure"
            ),
            html_url=job.html_url,
        )

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.started_at and self.completed_at and self.completed_at < self.started_at:
            msg = "completed_at must not be earlier than started_at"
            raise ValueError(msg)
        return self


class ByteRange(ContractModel):
    """A half-open byte range ``[start, end)`` of a raw log."""

    start: NonNegativeInt
    end: NonNegativeInt

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end <= self.start:
            msg = "end must be greater than start"
            raise ValueError(msg)
        return self


class PipelineLog(ContractModel):
    """Handle to a stored raw log (the text itself lives in the evidence file store).

    Attributes:
        run_id: Workflow run the job belongs to.
        job_id: Job the log belongs to.
        storage_key: Key in the evidence file store.
        sha256: SHA-256 of the raw log as fetched.
        size_bytes: Size of the original raw log.
        truncated: Whether only parts were kept because of the size limit (OD-12).
        kept_ranges: Byte ranges of the original that were kept. Non-empty exactly when truncated.
        fetched_at: When the log was downloaded.
    """

    run_id: GitHubId
    job_id: GitHubId
    storage_key: NonEmptyStr = Field(max_length=512)
    sha256: Sha256Hex
    size_bytes: NonNegativeInt
    truncated: bool = False
    kept_ranges: tuple[ByteRange, ...] = ()
    fetched_at: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.truncated != bool(self.kept_ranges):
            msg = "kept_ranges must be non-empty exactly when truncated is true"
            raise ValueError(msg)
        if any(r.end > self.size_bytes for r in self.kept_ranges):
            msg = "kept_ranges must lie within size_bytes"
            raise ValueError(msg)
        return self


class MissingLog(ContractModel):
    """A job whose log could not be used.

    Attributes:
        job_id: The job.
        reason: ``expired``, ``unavailable``, ``empty`` or ``error``.
        detail: Safe, short explanation.
    """

    job_id: GitHubId
    reason: Literal["expired", "unavailable", "empty", "error"]
    detail: str | None = Field(default=None, max_length=500)


class LogSegment(ContractModel):
    """A referenced excerpt of a job's log. Its ID is its evidence ID.

    The segment carries everything needed to trace it back to the original log: the workflow run,
    the job, the step and the original line range, plus the SHA-256 of the raw log. The ID is
    derived from that location (see :func:`derive_evidence_id`), not from the text, so identical
    text in another job, run or line range has a different ID.

    Attributes:
        segment_id: Equals the evidence ID of ``log_ref``.
        run_id: Workflow run the job belongs to.
        job_id: Job the segment belongs to.
        step_name: Workflow step, when known.
        start_line: First original line (1-based).
        end_line: Last original line (inclusive).
        log_sha256: SHA-256 of the raw log the lines refer to. It identifies the log content and
            lets a reader check that a re-fetched log is the same. It is not the ID.
        text: Redacted, normalized excerpt.
        kind: ``error``, ``stack_trace`` or ``failure_message``.
        matched_rules: Names of the pattern rules that selected the segment.
    """

    segment_id: EvidenceId
    run_id: GitHubId
    job_id: GitHubId
    step_name: str | None = Field(default=None, max_length=256)
    start_line: LineNumber
    end_line: LineNumber
    log_sha256: Sha256Hex
    text: NonEmptyStr = Field(max_length=100_000)
    kind: Literal["error", "stack_trace", "failure_message"]
    matched_rules: tuple[NonEmptyStr, ...] = ()

    @property
    def log_ref(self) -> LogRef:
        """The evidence reference that points at this segment's lines."""
        return LogRef(
            run_id=self.run_id,
            job_id=self.job_id,
            step_name=self.step_name,
            start_line=self.start_line,
            end_line=self.end_line,
            log_sha256=self.log_sha256,
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.end_line < self.start_line:
            msg = "end_line must be >= start_line"
            raise ValueError(msg)
        if self.segment_id != derive_evidence_id(self.log_ref):
            msg = "segment_id must equal the evidence ID of the segment's log reference"
            raise ValueError(msg)
        return self

    @classmethod
    def create(
        cls,
        *,
        run_id: int,
        job_id: int,
        start_line: int,
        end_line: int,
        log_sha256: str,
        text: str,
        kind: Literal["error", "stack_trace", "failure_message"],
        step_name: str | None = None,
        matched_rules: tuple[str, ...] = (),
    ) -> LogSegment:
        """Create a segment whose ``segment_id`` is derived from its reference."""
        ref = LogRef(
            run_id=run_id,
            job_id=job_id,
            step_name=step_name,
            start_line=start_line,
            end_line=end_line,
            log_sha256=log_sha256,
        )
        return cls(
            segment_id=derive_evidence_id(ref),
            run_id=run_id,
            job_id=job_id,
            step_name=step_name,
            start_line=start_line,
            end_line=end_line,
            log_sha256=log_sha256,
            text=text,
            kind=kind,
            matched_rules=matched_rules,
        )

    def to_evidence_item(self, *, registered_by: str = "log_preprocessing") -> EvidenceItem:
        """Register this segment as evidence."""
        return EvidenceItem.create(
            reference=self.log_ref, content=self.text, registered_by=registered_by
        )


class ProcessedLog(ContractModel):
    """Result of preprocessing one raw log.

    ``line_index`` is the normalized line index of the design: entry ``i`` is the original
    (raw-log) line number of normalized line ``i + 1``. It lets a reader map normalized text back
    to the raw log even when normalization drops lines. Each segment also carries its own original
    line range, and both of its end lines must appear in ``line_index``. ``line_count`` is
    additional metadata and always equals ``len(line_index)``.

    Attributes:
        run_id: The workflow run.
        job_id: The job.
        log_sha256: SHA-256 of the raw log that was processed.
        status: ``ok``, or ``no_segments`` when nothing usable was extracted.
        reason: Why nothing was extracted, when ``no_segments``.
        line_count: Number of lines in the normalized log.
        line_index: Original line number of each normalized line (strictly increasing, 1-based).
        segments: Extracted segments, in log order.
    """

    run_id: GitHubId
    job_id: GitHubId
    log_sha256: Sha256Hex
    status: Literal["ok", "no_segments"]
    reason: str | None = Field(default=None, max_length=500)
    line_count: NonNegativeInt
    line_index: tuple[LineNumber, ...] = ()
    segments: tuple[LogSegment, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.status == "no_segments") != (not self.segments):
            msg = "status 'no_segments' must match an empty segment list"
            raise ValueError(msg)
        if self.line_count != len(self.line_index):
            msg = "line_count must equal the length of line_index"
            raise ValueError(msg)
        if any(b <= a for a, b in pairwise(self.line_index)):
            msg = "line_index must be strictly increasing"
            raise ValueError(msg)
        known = set(self.line_index)
        for seg in self.segments:
            if (seg.run_id, seg.job_id, seg.log_sha256) != (
                self.run_id,
                self.job_id,
                self.log_sha256,
            ):
                msg = "every segment must belong to this run, job and log"
                raise ValueError(msg)
            if seg.start_line not in known or seg.end_line not in known:
                msg = "a segment's original lines must appear in line_index"
                raise ValueError(msg)
        if len({s.segment_id for s in self.segments}) != len(self.segments):
            msg = "duplicate segment_id"
            raise ValueError(msg)
        return self

    def normalized_line_of(self, original_line: int) -> int | None:
        """The 1-based normalized line for an original line, or ``None`` if it was dropped."""
        try:
            return self.line_index.index(original_line) + 1
        except ValueError:
            return None


class CategoryCandidate(ContractModel):
    """One candidate category of an ambiguous classification, with its supporting segments."""

    category: FailureCategory
    evidence_ids: tuple[EvidenceId, ...] = ()


class FailureClassification(ContractModel):
    """Per-job classification (FR-05.6).

    Rules: ``category`` is set exactly when the outcome is ``classified``. An ``ambiguous``
    outcome lists at least two distinct candidate categories. ``support_level`` is ordinal and is
    never a probability.

    Attributes:
        job_id: The job.
        outcome: ``classified``, ``ambiguous``, ``unsupported`` or ``unclassified``.
        category: The category, when classified.
        candidates: Candidate categories with their evidence IDs.
        support_level: Ordinal strength of the evidence behind the outcome.
        rationale: Short explanation.
        evidence_ids: IDs of the segments the outcome rests on.
        method: ``rules`` or ``rules+llm``.
    """

    job_id: GitHubId
    outcome: ClassificationOutcome
    category: FailureCategory | None = None
    candidates: tuple[CategoryCandidate, ...] = ()
    support_level: SupportLevel
    rationale: str = Field(max_length=2000)
    evidence_ids: tuple[EvidenceId, ...] = ()
    method: Literal["rules", "rules+llm"] = "rules"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        classified = self.outcome is ClassificationOutcome.CLASSIFIED
        if classified != (self.category is not None):
            msg = "category must be set exactly when outcome is 'classified'"
            raise ValueError(msg)
        if self.outcome is ClassificationOutcome.AMBIGUOUS:
            if len({c.category for c in self.candidates}) < 2:
                msg = "an ambiguous outcome needs at least two distinct candidate categories"
                raise ValueError(msg)
        elif self.outcome is ClassificationOutcome.UNCLASSIFIED and self.candidates:
            msg = "an unclassified outcome has no candidates"
            raise ValueError(msg)
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            msg = "duplicate evidence_ids"
            raise ValueError(msg)
        return self

    @property
    def categories(self) -> tuple[FailureCategory, ...]:
        """Every category an agent should consider: the category, or all candidates."""
        if self.category is not None:
            return (self.category,)
        return tuple(dict.fromkeys(c.category for c in self.candidates))


class StackFrame(ContractModel):
    """One stack frame, or one source location reported by a compiler."""

    file: str | None = Field(default=None, max_length=1024)
    line: LineNumber | None = None
    symbol: str | None = Field(default=None, max_length=512)


class LogFacts(ContractModel):
    """Structured facts extracted from the logs of one job. Every field is optional.

    A compiler error location is a single-entry ``stack_frames`` value.
    """

    exception_type: str | None = Field(default=None, max_length=512)
    message: str | None = Field(default=None, max_length=4000)
    failing_test: str | None = Field(default=None, max_length=512)
    stack_frames: tuple[StackFrame, ...] = ()
    missing_artifact: str | None = Field(default=None, max_length=512)
    missing_version: str | None = Field(default=None, max_length=128)
    docker_instruction: str | None = Field(default=None, max_length=1024)
    docker_stage: str | None = Field(default=None, max_length=256)
    variable_name: str | None = Field(default=None, max_length=256)
