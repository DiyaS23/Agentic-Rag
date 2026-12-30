"""Unit tests for the raw log collector, using ``FakeGitHubClient`` and the 5.3 fixtures."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from buildsage.common.errors import (
    GitHubConfigError,
    GitHubTimeoutError,
    NotFoundError,
    RateLimitedError,
)
from buildsage.contracts.pipeline import PipelineLog, RepositoryRef
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from buildsage.pipeline.github.logs import InMemoryLogSink, LogCollector, plan_kept_ranges
from tests.pipeline.github.fixtures import (
    GITHUB_FIXTURES,
    load_client,
    load_jobs,
    load_run,
    oversized_log_bytes,
    scenario_names,
)

REPO = RepositoryRef.parse("example-org/orders-service")
NOW = datetime(2026, 1, 15, 10, 30, tzinfo=UTC)
LIMIT = 1_000_000


def _collector(
    client: FakeGitHubClient, sink: InMemoryLogSink | None = None, limit: int = 10_000_000
) -> tuple[LogCollector, InMemoryLogSink]:
    sink = sink or InMemoryLogSink()
    return LogCollector(client, sink, max_log_bytes=limit, clock=lambda: NOW), sink


@pytest.mark.parametrize("scenario", scenario_names())
def test_bytes_and_hash_equal_the_fixture(scenario: str) -> None:
    run = load_run(scenario)
    collector, sink = _collector(load_client(scenario))
    result = collector.collect(REPO, run.run_id)

    failed_ids = [j.job_id for j in load_jobs(scenario) if j.conclusion == "failure"]
    assert [f.job_id for f in result.failed_jobs] == failed_ids
    assert set(result.logs) | {m.job_id for m in result.missing} == set(failed_ids)
    for job_id, log in result.logs.items():
        raw = (GITHUB_FIXTURES / scenario / "logs" / f"{job_id}.txt").read_bytes()
        assert sink.get(log.storage_key) == raw
        assert log.sha256 == hashlib.sha256(raw).hexdigest()
        assert log.size_bytes == len(raw)
        assert (log.run_id, log.job_id) == (run.run_id, job_id)
        assert log.truncated is False
        assert log.kept_ranges == ()
        assert log.fetched_at == NOW


def test_multiple_failed_jobs_each_get_a_log() -> None:
    scenario = "multiple_failed_jobs_test_and_docker"
    collector, sink = _collector(load_client(scenario))
    result = collector.collect(REPO, load_run(scenario).run_id)
    assert len(result.logs) >= 2
    assert result.missing == ()
    assert len(sink) == len(result.logs)


SCENARIO = "multiple_failed_jobs_test_and_docker"


def _failed_ids() -> list[int]:
    return [j.job_id for j in load_jobs(SCENARIO) if j.conclusion == "failure"]


def _run_with(logs: dict[int, bytes | Exception]) -> tuple[FakeGitHubClient, int]:
    run = load_run(SCENARIO)
    client = FakeGitHubClient(
        runs=[run],
        jobs={run.run_id: load_jobs(SCENARIO)},
        logs=logs,  # type: ignore[arg-type]
    )
    return client, run.run_id


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (NotFoundError("gone", details={"reason": "expired", "status": "410"}), "expired"),
        (NotFoundError("gone", details={"reason": "unavailable"}), "unavailable"),
        (NotFoundError("gone"), "unavailable"),
        (GitHubTimeoutError("timed out"), "error"),
    ],
)
def test_per_job_errors_become_missing_logs_and_collection_continues(
    error: Exception, reason: str
) -> None:
    first, *rest = _failed_ids()
    good = b"line one\nline two\n"
    client, run_id = _run_with({first: error, **dict.fromkeys(rest, good)})  # type: ignore[dict-item]
    collector, sink = _collector(client)
    result = collector.collect(REPO, run_id)

    assert [m.job_id for m in result.missing] == [first]
    assert result.missing[0].reason == reason
    assert result.missing[0].detail is not None
    assert set(result.logs) == set(rest)
    assert len(result.failed_jobs) == len(rest) + 1
    for log in result.logs.values():
        assert sink.get(log.storage_key) == good


def test_job_without_log_is_unavailable() -> None:
    first, *rest = _failed_ids()
    client, run_id = _run_with(dict.fromkeys(rest, b"x\n"))
    result = _collector(client)[0].collect(REPO, run_id)
    assert [(m.job_id, m.reason) for m in result.missing] == [(first, "unavailable")]


def test_empty_log_is_missing_and_not_stored() -> None:
    first, *rest = _failed_ids()
    empty = (GITHUB_FIXTURES / "_errors" / "empty_log.txt").read_bytes()
    client, run_id = _run_with({first: empty, **dict.fromkeys(rest, b"x\n")})
    collector, sink = _collector(client)
    result = collector.collect(REPO, run_id)
    assert [(m.job_id, m.reason) for m in result.missing] == [(first, "empty")]
    assert first not in result.logs
    assert len(sink) == len(rest)


def test_binary_log_is_stored_unmodified() -> None:
    first, *rest = _failed_ids()
    binary = (GITHUB_FIXTURES / "_errors" / "binary_log.bin").read_bytes()
    client, run_id = _run_with({first: binary, **dict.fromkeys(rest, b"x\n")})
    collector, sink = _collector(client)
    result = collector.collect(REPO, run_id)
    assert sink.get(result.logs[first].storage_key) == binary


def test_rate_limit_aborts_collection() -> None:
    first, *rest = _failed_ids()
    client, run_id = _run_with({first: b"x\n", rest[0]: RateLimitedError("slow down")})
    collector, _ = _collector(client)
    with pytest.raises(RateLimitedError):
        collector.collect(REPO, run_id)


def test_configuration_error_is_re_raised() -> None:
    first, *_ = _failed_ids()
    client, run_id = _run_with({first: GitHubConfigError("no token")})
    with pytest.raises(GitHubConfigError):
        _collector(client)[0].collect(REPO, run_id)


def test_oversized_log_is_truncated_with_head_and_tail_ranges() -> None:
    first, *rest = _failed_ids()
    # The real client returns at most LIMIT + 1 bytes of an over-limit log.
    fetched = oversized_log_bytes()[: LIMIT + 1]
    client, run_id = _run_with({first: fetched, **dict.fromkeys(rest, b"x\n")})
    collector, sink = _collector(client, limit=LIMIT)
    log = collector.collect(REPO, run_id).logs[first]

    assert log.truncated is True
    assert log.size_bytes == LIMIT + 1
    assert log.sha256 == hashlib.sha256(fetched).hexdigest()
    assert sink.get(log.storage_key) == fetched
    PipelineLog.model_validate(log.model_dump())  # satisfies the contract validator
    head, tail = log.kept_ranges
    assert head.start == 0
    assert tail.end == len(fetched)
    assert head.end < tail.start
    assert (head.end - head.start) + (tail.end - tail.start) <= LIMIT
    # No window splits a line.
    assert fetched[head.end - 1 : head.end] == b"\n"
    assert fetched[tail.start - 1 : tail.start] == b"\n"


def test_untruncated_log_at_the_limit_has_no_ranges() -> None:
    data = b"a\n" * (LIMIT // 2)
    assert len(data) == LIMIT
    assert plan_kept_ranges(data, max_log_bytes=LIMIT) == ()


def test_full_oversized_log_from_a_client_that_does_not_cap() -> None:
    data = oversized_log_bytes(count=2000)
    ranges = plan_kept_ranges(data, max_log_bytes=10_000)
    head, tail = ranges
    assert head.end <= 5_000
    assert len(data) - tail.start <= 5_000
    assert data[tail.start :].endswith(b"exit code 1.")
    assert data[: head.end].endswith(b"\n")


def test_window_without_newline_is_cut_at_the_budget() -> None:
    ranges = plan_kept_ranges(b"x" * 3000, max_log_bytes=2000)
    assert [(r.start, r.end) for r in ranges] == [(0, 1000), (2000, 3000)]


def test_overlapping_windows_collapse_to_one_range() -> None:
    ranges = plan_kept_ranges(b"x" * 1001, max_log_bytes=1000)
    assert all(r.end <= 1001 for r in ranges)
    assert ranges[0].start == 0
    assert ranges[-1].end == 1001


def test_head_fraction_one_keeps_only_the_head() -> None:
    ranges = plan_kept_ranges(b"ab\n" * 1000, max_log_bytes=1000, head_fraction=1.0)
    assert len(ranges) == 1
    assert ranges[0].start == 0


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_log_bytes"):
        LogCollector(FakeGitHubClient(), InMemoryLogSink(), max_log_bytes=0)
    with pytest.raises(ValueError, match="head_fraction"):
        LogCollector(FakeGitHubClient(), InMemoryLogSink(), max_log_bytes=10, head_fraction=2)
