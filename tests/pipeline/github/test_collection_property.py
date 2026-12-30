"""Property test for job collection completeness under missing logs.

Feature: buildsage-requirements, Property 4: Job collection completeness under missing logs

**Validates: Requirements 3.3, 3.4, 3.8, 5.10**

Scope decision: every generated log is smaller than ``max_log_bytes``, so truncation never applies
here. Truncation is covered by the unit tests of ``plan_kept_ranges``. ``RateLimitedError`` and
configuration errors abort collection (task 6.6 policy) and are checked in an example test.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from buildsage.common.errors import (
    BuildSageError,
    GitHubUpstreamError,
    NotFoundError,
    RateLimitedError,
)
from buildsage.contracts.pipeline import LogSegment, RepositoryRef, WorkflowJob
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from buildsage.pipeline.classification.classifier import classify_jobs
from buildsage.pipeline.github.logs import InMemoryLogSink, LogCollector
from buildsage.pipeline.logs.processor import LogProcessor

REPO = RepositoryRef.parse("example-org/orders-service")
RUN_ID = 4242
MAX_LOG_BYTES = 1_000_000

CONCLUSIONS = ("failure", "success", "cancelled", "skipped", None)
MISSING_KINDS = ("expired", "unavailable", "empty", "error")

_ERROR_LINES = st.sampled_from(
    [
        "ERROR: Process completed with exit code 1.",
        "java.lang.NullPointerException: boom",
        "npm ERR! code ELIFECYCLE",
        "FAILED tests/test_x.py::test_y - AssertionError",
        "Could not resolve dependencies for project",
    ]
)
_INFO_LINES = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=126), min_size=0, max_size=60
)
_TEXT_LOGS = st.lists(st.one_of(_ERROR_LINES, _INFO_LINES), min_size=1, max_size=40).map(
    lambda lines: ("\n".join(lines) + "\n").encode()
)
_BINARY_LOGS = st.binary(min_size=1, max_size=2000)
LOG_BYTES = st.one_of(_TEXT_LOGS, _BINARY_LOGS)


@dataclass(frozen=True)
class Scenario:
    """One generated run: its jobs, and how each failed job's log behaves."""

    jobs: tuple[WorkflowJob, ...]
    logs: dict[int, bytes | BuildSageError]
    missing_kinds: dict[int, str]  # job_id -> expected MissingLog reason
    available: dict[int, bytes]  # job_id -> bytes served


def _job(job_id: int, conclusion: str | None) -> WorkflowJob:
    return WorkflowJob(
        job_id=job_id,
        run_id=RUN_ID,
        name=f"job-{job_id}",
        status="completed" if conclusion else "in_progress",
        conclusion=conclusion,
        html_url=f"https://github.com/example-org/orders-service/actions/runs/{RUN_ID}/job/{job_id}",
    )


def _error_for(kind: str) -> bytes | BuildSageError:
    if kind == "expired":
        return NotFoundError("log expired", details={"reason": "expired"})
    if kind == "unavailable":
        return NotFoundError("log gone", details={"reason": "unavailable"})
    if kind == "empty":
        return b""
    return GitHubUpstreamError("upstream failed")


@st.composite
def scenarios(draw: st.DrawFn) -> Scenario:
    job_ids = draw(st.lists(st.integers(1, 10**9), min_size=0, max_size=12, unique=True))
    conclusions = draw(
        st.lists(st.sampled_from(CONCLUSIONS), min_size=len(job_ids), max_size=len(job_ids))
    )
    jobs = tuple(_job(i, c) for i, c in zip(job_ids, conclusions, strict=True))
    logs: dict[int, bytes | BuildSageError] = {}
    missing: dict[int, str] = {}
    available: dict[int, bytes] = {}
    for job in jobs:
        if not job.is_failure:
            # Logs of non-failed jobs must never be requested; serve something to prove it.
            logs[job.job_id] = b"not requested\n"
            continue
        if draw(st.booleans()):
            kind = draw(st.sampled_from(MISSING_KINDS))
            missing[job.job_id] = kind
            logs[job.job_id] = _error_for(kind)
        else:
            data = draw(LOG_BYTES)
            available[job.job_id] = data
            logs[job.job_id] = data
    return Scenario(jobs=jobs, logs=logs, missing_kinds=missing, available=available)


@given(scenarios())
def test_collection_is_complete_under_missing_logs(scenario: Scenario) -> None:
    """Feature: buildsage-requirements, Property 4: Job collection completeness under missing logs

    Validates: Requirements 3.3, 3.4, 3.8, 5.10
    """
    client = FakeGitHubClient(jobs={RUN_ID: scenario.jobs}, logs=scenario.logs)
    sink = InMemoryLogSink()
    result = LogCollector(client, sink, max_log_bytes=MAX_LOG_BYTES).collect(REPO, RUN_ID)

    expected_failed = {j.job_id for j in scenario.jobs if j.conclusion == "failure"}

    # Every failed job is returned, and only failed jobs.
    assert {f.job_id for f in result.failed_jobs} == expected_failed
    assert len(result.failed_jobs) == len(expected_failed)
    assert {j.job_id for j in result.other_jobs} == {
        j.job_id for j in scenario.jobs
    } - expected_failed

    # Logs of jobs that did not fail were never requested.
    requested = {ident for op, _, ident in client.requests if op == "download_job_log"}
    assert requested == expected_failed

    # MissingLog records match the injected failures, with the right reason.
    assert len(result.missing) == len(scenario.missing_kinds)
    assert {m.job_id: m.reason for m in result.missing} == scenario.missing_kinds

    # Every other failed job keeps identical bytes and hash.
    assert set(result.logs) == set(scenario.available)
    for job_id, raw in scenario.available.items():
        log = result.logs[job_id]
        assert sink.get(log.storage_key) == raw
        assert log.sha256 == hashlib.sha256(raw).hexdigest()
        assert log.size_bytes == len(raw)
        assert log.truncated is False

    # Exactly one classification per failed job (missing logs give an empty segment list).
    processor = LogProcessor()
    segments: dict[int, tuple[LogSegment, ...]] = {}
    for failed in result.failed_jobs:
        job_id = failed.job_id
        if job_id in result.logs:
            raw = sink.get(result.logs[job_id].storage_key)
            segments[job_id] = processor.process(
                raw, run_id=RUN_ID, job_id=job_id
            ).processed.segments
        else:
            segments[job_id] = ()
    classifications = classify_jobs(segments)
    assert len(classifications) == len(expected_failed)
    assert sorted(c.job_id for c in classifications) == sorted(expected_failed)
    for job_id in scenario.missing_kinds:
        (c,) = (c for c in classifications if c.job_id == job_id)
        assert c.outcome == "unclassified"


def test_rate_limit_aborts_collection() -> None:
    """A rate limit is not recorded as a missing log: collection aborts (6.6 policy)."""
    jobs = (_job(1, "failure"), _job(2, "failure"))
    client = FakeGitHubClient(
        jobs={RUN_ID: jobs}, logs={1: b"ok\n", 2: RateLimitedError("limit reached")}
    )
    with pytest.raises(RateLimitedError):
        LogCollector(client, InMemoryLogSink(), max_log_bytes=MAX_LOG_BYTES).collect(REPO, RUN_ID)
