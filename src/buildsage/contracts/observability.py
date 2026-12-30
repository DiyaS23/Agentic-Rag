"""Error and step-record contracts used by every agent, the graph, the API, and persistence."""

from __future__ import annotations

from pydantic import Field

from buildsage.contracts.base import AwareDatetime, ContractModel, NonEmptyStr, NonNegativeInt
from buildsage.contracts.enums import AgentStatus


class ErrorInfo(ContractModel):
    """A safe, serializable description of a failure.

    ``message`` never contains secrets. It is produced by
    :meth:`buildsage.common.errors.BuildSageError.to_error_info`, which redacts it.

    Attributes:
        code: Stable machine-readable code such as ``"github.rate_limited"``.
        message: Human-readable explanation without secrets or internal details.
        component: The module that raised the error, for example ``"github"`` or ``"llm"``.
        retryable: Whether retrying the same operation later could succeed.
    """

    code: NonEmptyStr = Field(max_length=128)
    message: str = Field(max_length=2000)
    component: NonEmptyStr = Field(max_length=128)
    retryable: bool


class StepRecord(ContractModel):
    """Timing and status of one executed graph step (NFR-29.5).

    Attributes:
        name: Node name, for example ``"analyze_logs"``.
        status: Outcome of the step.
        started_at: When the step began (timezone aware).
        duration_ms: Wall-clock duration in milliseconds.
        job_ids: Jobs the step handled, if any.
        notes: Short notes such as a degradation reason.
    """

    name: NonEmptyStr = Field(max_length=128)
    status: AgentStatus
    started_at: AwareDatetime
    duration_ms: NonNegativeInt
    job_ids: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()
