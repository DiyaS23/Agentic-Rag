"""Unit tests for the job collector, using ``FakeGitHubClient`` and the 5.3 fixtures."""

from __future__ import annotations

import pytest

from buildsage.common.errors import NotFoundError
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from buildsage.pipeline.github.jobs import JobCollector
from tests.pipeline.github.fixtures import load_client, load_jobs, load_run, scenario_names

REPO = RepositoryRef.parse("example-org/orders-service")


@pytest.mark.parametrize("scenario", scenario_names())
def test_every_failed_job_is_returned_with_failed_steps(scenario: str) -> None:
    run = load_run(scenario)
    jobs = load_jobs(scenario)
    result = JobCollector(load_client(scenario)).collect(REPO, run.run_id)

    expected = [j for j in jobs if j.conclusion == "failure"]
    assert [f.job_id for f in result.failed_jobs] == [j.job_id for j in expected]
    assert all(f.conclusion == "failure" for f in result.failed_jobs)
    for failed, job in zip(result.failed_jobs, expected, strict=True):
        steps = [(s.number, s.name) for s in job.steps if s.conclusion == "failure"]
        assert [(s.number, s.name) for s in failed.failed_steps] == steps
    assert {j.job_id for j in result.other_jobs} == {j.job_id for j in jobs} - {
        j.job_id for j in expected
    }
    assert all(j.conclusion != "failure" for j in result.other_jobs)


def test_multiple_failed_jobs_are_all_returned() -> None:
    scenario = "multiple_failed_jobs_test_and_docker"
    result = JobCollector(load_client(scenario)).collect(REPO, load_run(scenario).run_id)
    assert len(result.failed_jobs) >= 2


def test_unknown_run_raises_not_found() -> None:
    with pytest.raises(NotFoundError):
        JobCollector(FakeGitHubClient()).collect(REPO, 123)
