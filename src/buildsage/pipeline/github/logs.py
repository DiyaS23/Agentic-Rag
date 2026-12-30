"""Raw log collector (FR-03.3 to FR-03.7).

For every failed job the collector downloads the raw log, writes the bytes unmodified to a
caller-provided :class:`LogSink`, and returns a :class:`PipelineLog` handle. Log content is only
ever handled as ``bytes``. It is never decoded, parsed or executed here.

Where the logs are stored is undecided (Q-12), so this module does not choose a location. The
caller passes a sink.

Truncation (OD-12, provisional; the limit is ``Settings.max_log_bytes``):

* ``HttpGitHubClient.download_job_log`` returns at most ``max_log_bytes + 1`` bytes. A result of
  more than ``max_log_bytes`` bytes therefore means "the log is over the limit", and the bytes are
  only the **first** ``max_log_bytes + 1`` bytes of it. The true size is unknown.
* ``sha256`` and ``size_bytes`` describe the bytes as fetched. When ``truncated`` is true,
  ``size_bytes`` is a lower bound of the original size, not the original size. This keeps
  ``kept_ranges`` inside ``size_bytes`` as the ``PipelineLog`` validator requires.
* The sink receives the fetched bytes unmodified (at most ``max_log_bytes + 1``), so byte offsets
  and line numbers of the stored log equal those of the fetched log. ``kept_ranges`` tell readers
  which windows to use: a head window and a tail window, each ending or starting on a line
  boundary when the window contains one. ``head_fraction`` sets the split of the
  ``max_log_bytes`` budget (default one half each).
* Limitation: because the client cannot fetch a byte range, the "tail" window is the tail of the
  fetched prefix, not the end of the real log. Failure indicators at the very end of an oversized
  log are not recovered. That needs a ranged download in the client and the protocol.

Failure policy:

* ``NotFoundError`` with reason ``expired`` gives ``MissingLog("expired")``; any other
  ``NotFoundError`` gives ``"unavailable"``. A zero-byte log gives ``"empty"``. Any other
  ``GitHubError`` for one job (timeout, upstream error) gives ``"error"`` with a short detail.
  Collection continues with the remaining jobs.
* ``RateLimitedError`` aborts the collection and is re-raised. Continuing would fail every
  remaining job, and recording it would hide that a retry later could succeed.
* ``GitHubConfigError`` and ``RepositoryNotAccessibleError`` are re-raised: they affect the whole
  run, not one job.

No evidence item is registered for a raw log handle. ``LogRef`` needs a line range of at least
one line and a ``LogRef`` for the whole log would need a line count that is unknown here (and
cannot be known for a truncated log). Segment evidence is produced by task 7.3.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final, Protocol

from buildsage.common.errors import (
    GitHubConfigError,
    GitHubError,
    NotFoundError,
    RateLimitedError,
    RepositoryNotAccessibleError,
)
from buildsage.contracts.pipeline import (
    ByteRange,
    FailedJob,
    MissingLog,
    PipelineLog,
    RepositoryRef,
    WorkflowJob,
)
from buildsage.contracts.protocols import GitHubClient
from buildsage.pipeline.github.jobs import JobCollector

_NEWLINE: Final = b"\n"
_MAX_DETAIL: Final = 200

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class LogSink(Protocol):
    """Where raw logs are stored. The caller decides (Q-12 is pending)."""

    def put(self, run_id: int, job_id: int, data: bytes) -> str:
        """Store ``data`` unmodified and return its ``storage_key``."""
        ...


class InMemoryLogSink:
    """A :class:`LogSink` that keeps logs in a dictionary. For tests."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}

    def put(self, run_id: int, job_id: int, data: bytes) -> str:
        """Store ``data`` and return the key ``"<run_id>/<job_id>.log"``."""
        key = f"{run_id}/{job_id}.log"
        self._data[key] = bytes(data)
        return key

    def get(self, storage_key: str) -> bytes:
        """Return the bytes stored under ``storage_key``."""
        return self._data[storage_key]

    def __len__(self) -> int:
        return len(self._data)


@dataclass(frozen=True, slots=True)
class CollectedLogs:
    """Result of collecting the logs of one run.

    Every failed job has exactly one outcome: an entry in ``logs`` or one in ``missing``.

    Attributes:
        failed_jobs: Every failed job of the run (never reduced by missing logs).
        logs: Log handle per job ID.
        missing: Jobs whose log could not be used, with a reason.
        other_jobs: Jobs that did not fail. They are not investigated.
    """

    failed_jobs: tuple[FailedJob, ...]
    logs: dict[int, PipelineLog] = field(default_factory=dict)
    missing: tuple[MissingLog, ...] = ()
    other_jobs: tuple[WorkflowJob, ...] = ()


def plan_kept_ranges(
    data: bytes, *, max_log_bytes: int, head_fraction: float = 0.5
) -> tuple[ByteRange, ...]:
    """Choose the head and tail windows to keep of an over-limit log.

    The two windows together hold at most ``max_log_bytes`` bytes. The head window ends after the
    last newline within its budget. The tail window starts after the first newline within its
    budget, so neither window splits a line when the budget contains a newline. Without a
    newline the window is cut at the byte budget. If the windows would touch or overlap, the whole
    of ``data`` is kept as one range.

    Returns an empty tuple when ``data`` is not larger than ``max_log_bytes``.
    """
    size = len(data)
    if size <= max_log_bytes:
        return ()
    head_budget = int(max_log_bytes * head_fraction)
    tail_budget = max_log_bytes - head_budget

    head_end = 0
    if head_budget > 0:
        cut = data.rfind(_NEWLINE, 0, head_budget)
        head_end = cut + 1 if cut >= 0 else head_budget

    tail_start = size
    if tail_budget > 0:
        floor = size - tail_budget
        # A window starting exactly at ``floor`` is on a line boundary when the byte before is LF.
        if floor == 0 or data[floor - 1 : floor] == _NEWLINE:
            tail_start = floor
        else:
            cut = data.find(_NEWLINE, floor)
            tail_start = cut + 1 if cut >= 0 else floor

    ranges: list[ByteRange] = []
    if head_end >= tail_start:
        return (ByteRange(start=0, end=size),)
    if head_end > 0:
        ranges.append(ByteRange(start=0, end=head_end))
    if tail_start < size:
        ranges.append(ByteRange(start=tail_start, end=size))
    if not ranges:  # both budgets are zero: keep a single byte-bounded head
        ranges.append(ByteRange(start=0, end=min(size, max_log_bytes)))
    return tuple(ranges)


class LogCollector:
    """Collect the failed jobs of a run and their raw logs.

    Args:
        client: Read-only GitHub gateway.
        sink: Where raw logs are written.
        max_log_bytes: Log size limit (``Settings.max_log_bytes``, OD-12 provisional).
        head_fraction: Share of ``max_log_bytes`` given to the head window, in ``[0, 1]``.
        clock: Returns the current time, timezone-aware. Injectable for tests.
    """

    def __init__(
        self,
        client: GitHubClient,
        sink: LogSink,
        *,
        max_log_bytes: int,
        head_fraction: float = 0.5,
        clock: Clock = _utc_now,
    ) -> None:
        if max_log_bytes < 1:
            msg = "max_log_bytes must be at least 1"
            raise ValueError(msg)
        if not 0.0 <= head_fraction <= 1.0:
            msg = "head_fraction must be between 0 and 1"
            raise ValueError(msg)
        self._client = client
        self._sink = sink
        self._max = max_log_bytes
        self._head_fraction = head_fraction
        self._clock = clock
        self._jobs = JobCollector(client)

    def collect(self, repository: RepositoryRef, run_id: int) -> CollectedLogs:
        """List the run's jobs and collect the log of every failed job.

        Raises:
            NotFoundError: The run does not exist.
            RateLimitedError: The rate limit is exhausted. Collection stops.
            GitHubConfigError: The token is missing.
            RepositoryNotAccessibleError: The repository is not readable.
        """
        jobs = self._jobs.collect(repository, run_id)
        logs: dict[int, PipelineLog] = {}
        missing: list[MissingLog] = []
        for job in jobs.failed_jobs:
            outcome = self.collect_job(repository, job)
            if isinstance(outcome, PipelineLog):
                logs[job.job_id] = outcome
            else:
                missing.append(outcome)
        return CollectedLogs(
            failed_jobs=jobs.failed_jobs,
            logs=logs,
            missing=tuple(missing),
            other_jobs=jobs.other_jobs,
        )

    def collect_job(self, repository: RepositoryRef, job: FailedJob) -> PipelineLog | MissingLog:
        """Download, store and describe the log of one failed job.

        Raises:
            RateLimitedError, GitHubConfigError, RepositoryNotAccessibleError: see :meth:`collect`.
        """
        try:
            data = self._client.download_job_log(repository, job.job_id)
        except (RateLimitedError, GitHubConfigError, RepositoryNotAccessibleError):
            raise
        except NotFoundError as exc:
            if exc.details.get("reason") == "expired":
                return MissingLog(job_id=job.job_id, reason="expired", detail=_detail(exc))
            return MissingLog(job_id=job.job_id, reason="unavailable", detail=_detail(exc))
        except GitHubError as exc:
            return MissingLog(job_id=job.job_id, reason="error", detail=_detail(exc))
        fetched_at = self._clock()
        if not data:
            return MissingLog(job_id=job.job_id, reason="empty", detail="The log has no content")
        kept = plan_kept_ranges(data, max_log_bytes=self._max, head_fraction=self._head_fraction)
        key = self._sink.put(job.run_id, job.job_id, data)
        return PipelineLog(
            run_id=job.run_id,
            job_id=job.job_id,
            storage_key=key,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            truncated=bool(kept),
            kept_ranges=kept,
            fetched_at=fetched_at,
        )


def _detail(exc: GitHubError) -> str:
    return f"{type(exc).__name__}: {exc.message}"[:_MAX_DETAIL]


__all__ = [
    "CollectedLogs",
    "InMemoryLogSink",
    "LogCollector",
    "LogSink",
    "plan_kept_ranges",
]
