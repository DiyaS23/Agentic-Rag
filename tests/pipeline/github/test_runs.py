"""Unit tests for the workflow run collector, using ``FakeGitHubClient`` and the 5.3 fixtures."""

from __future__ import annotations

from datetime import timedelta

import pytest

from buildsage.common.errors import NotFoundError, RunNotFailedError
from buildsage.common.settings import Settings
from buildsage.contracts.pipeline import RepositoryRef, WorkflowRun
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from buildsage.pipeline.github.runs import RunCollector
from tests.pipeline.github.fixtures import load_run, scenario_names

REPO = RepositoryRef.parse("example-org/orders-service")


def _variant(base: WorkflowRun, run_id: int, conclusion: str | None) -> WorkflowRun:
    status = "completed" if conclusion is not None else "in_progress"
    return base.model_copy(
        update={
            "run_id": run_id,
            "conclusion": conclusion,
            "status": status,
            "created_at": base.created_at - timedelta(minutes=run_id % 1000),
        }
    )


@pytest.fixture
def failed_runs() -> list[WorkflowRun]:
    return [load_run(name) for name in scenario_names()]


@pytest.fixture
def mixed_runs(failed_runs: list[WorkflowRun]) -> list[WorkflowRun]:
    """Failed fixture runs interleaved with generated non-failed runs."""
    base = failed_runs[0]
    others = [
        _variant(base, 9_000_000_001, "success"),
        _variant(base, 9_000_000_002, "cancelled"),
        _variant(base, 9_000_000_003, None),
    ]
    return [others[0], failed_runs[0], others[1], *failed_runs[1:], others[2]]


def _collector(client: FakeGitHubClient, max_runs: int = 20) -> RunCollector:
    return RunCollector(client, max_runs=max_runs)


def test_lists_only_failed_runs_in_source_order(
    mixed_runs: list[WorkflowRun], failed_runs: list[WorkflowRun]
) -> None:
    result = _collector(FakeGitHubClient(runs=mixed_runs)).list_failed_runs(REPO)
    assert [r.run_id for r in result] == [r.run_id for r in failed_runs]
    assert all(r.conclusion == "failure" for r in result)


def test_limit_caps_the_result(
    mixed_runs: list[WorkflowRun], failed_runs: list[WorkflowRun]
) -> None:
    result = _collector(FakeGitHubClient(runs=mixed_runs)).list_failed_runs(REPO, limit=3)
    assert [r.run_id for r in result] == [r.run_id for r in failed_runs[:3]]


def test_settings_cap_applies_when_limit_is_larger_or_missing(
    mixed_runs: list[WorkflowRun],
) -> None:
    client = FakeGitHubClient(runs=mixed_runs)
    collector = _collector(client, max_runs=2)
    assert len(collector.list_failed_runs(REPO)) == 2
    assert len(collector.list_failed_runs(REPO, limit=50)) == 2
    assert client.requests[-1][0] == "list_workflow_runs"


def test_default_cap_matches_settings(mixed_runs: list[WorkflowRun]) -> None:
    max_runs = Settings().github_max_runs
    result = _collector(FakeGitHubClient(runs=mixed_runs), max_runs=max_runs).list_failed_runs(REPO)
    assert len(result) <= max_runs


def test_empty_repository_gives_empty_tuple() -> None:
    assert _collector(FakeGitHubClient()).list_failed_runs(REPO) == ()


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit_is_rejected_without_a_request(limit: int) -> None:
    client = FakeGitHubClient()
    with pytest.raises(ValueError, match="limit"):
        _collector(client).list_failed_runs(REPO, limit=limit)
    assert client.requests == []


def test_invalid_max_runs_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_runs"):
        RunCollector(FakeGitHubClient(), max_runs=0)


class _MisbehavingClient(FakeGitHubClient):
    """Ignores the conclusion filter and the limit."""

    def list_workflow_runs(  # type: ignore[override]
        self, repository: RepositoryRef, *, conclusion: str | None = "failure", limit: int = 20
    ) -> tuple[WorkflowRun, ...]:
        return self._runs


def test_collector_filters_and_caps_again_for_a_misbehaving_client(
    mixed_runs: list[WorkflowRun], failed_runs: list[WorkflowRun]
) -> None:
    client = _MisbehavingClient(runs=mixed_runs)
    result = _collector(client).list_failed_runs(REPO, limit=2)
    assert [r.run_id for r in result] == [r.run_id for r in failed_runs[:2]]
    unfiltered = _collector(client).list_failed_runs(REPO)
    assert all(r.conclusion == "failure" for r in unfiltered)


def test_get_run_returns_the_run(failed_runs: list[WorkflowRun]) -> None:
    run = failed_runs[0]
    assert _collector(FakeGitHubClient(runs=failed_runs)).get_run(REPO, run.run_id) == run


def test_unknown_run_raises_not_found(failed_runs: list[WorkflowRun]) -> None:
    collector = _collector(FakeGitHubClient(runs=failed_runs))
    with pytest.raises(NotFoundError):
        collector.get_run(REPO, 1)
    with pytest.raises(NotFoundError):
        collector.get_failed_run(REPO, 1)


def test_get_failed_run_accepts_a_failed_run(failed_runs: list[WorkflowRun]) -> None:
    run = failed_runs[0]
    assert _collector(FakeGitHubClient(runs=failed_runs)).get_failed_run(REPO, run.run_id) == run


@pytest.mark.parametrize("conclusion", ["success", "cancelled", None])
def test_non_failed_run_is_rejected_with_its_conclusion(
    failed_runs: list[WorkflowRun], conclusion: str | None
) -> None:
    run = _variant(failed_runs[0], 9_100_000_000, conclusion)
    collector = _collector(FakeGitHubClient(runs=[run]))
    with pytest.raises(RunNotFailedError) as info:
        collector.get_failed_run(REPO, run.run_id)
    assert info.value.conclusion == conclusion
    assert info.value.http_status == 409
    if conclusion is None:
        assert "conclusion" not in info.value.details
    else:
        assert info.value.details["conclusion"] == conclusion
