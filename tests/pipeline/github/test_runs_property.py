"""Property test for the workflow run collector.

Feature: buildsage-requirements, Property 3: Failed-run filtering and bounds
"""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from buildsage.contracts.pipeline import RepositoryRef, WorkflowRun
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from buildsage.pipeline.github.runs import RunCollector
from tests.contracts.strategies import workflow_runs

REPO = RepositoryRef.parse("example-org/orders-service")
CONCLUSIONS = ("failure", "success", "cancelled", "skipped", None)


class IgnoringClient:
    """Misbehaving client: ignores ``conclusion`` and ``limit`` and returns every run."""

    def __init__(self, runs: list[WorkflowRun]) -> None:
        self._runs = tuple(runs)

    def list_workflow_runs(
        self, repository: RepositoryRef, *, conclusion: str | None = "failure", limit: int = 20
    ) -> tuple[WorkflowRun, ...]:
        return self._runs


@st.composite
def run_lists(draw: st.DrawFn) -> list[WorkflowRun]:
    conclusions = draw(st.lists(st.sampled_from(CONCLUSIONS), max_size=30))
    runs: list[WorkflowRun] = []
    for index, conclusion in enumerate(conclusions):
        base = draw(workflow_runs(run_id=index + 1))
        status = "completed" if conclusion is not None else "in_progress"
        runs.append(
            base.model_copy(update={"repository": REPO, "conclusion": conclusion, "status": status})
        )
    return runs


@given(
    runs=run_lists(),
    max_runs=st.integers(min_value=1, max_value=40),
    limit=st.one_of(st.none(), st.integers(min_value=1, max_value=40)),
    misbehaving=st.booleans(),
)
def test_failed_runs_are_filtered_in_order_and_bounded(
    runs: list[WorkflowRun], max_runs: int, limit: int | None, misbehaving: bool
) -> None:
    """Feature: buildsage-requirements, Property 3: Failed-run filtering and bounds.

    **Validates: Requirements 2.1, 2.7**
    """
    client = IgnoringClient(runs) if misbehaving else FakeGitHubClient(runs=runs)
    collector = RunCollector(client, max_runs=max_runs)  # type: ignore[arg-type]

    result = collector.list_failed_runs(REPO, limit)

    bound = max_runs if limit is None else min(limit, max_runs)
    expected = [r for r in runs if r.conclusion == "failure"][:bound]
    assert list(result) == expected
    assert len(result) <= bound
