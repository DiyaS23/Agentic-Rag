"""Job collector (FR-03.1, FR-03.2, FR-03.8).

Depends only on the ``GitHubClient`` protocol. The client is injected, so tests use a fake.
"""

from __future__ import annotations

from dataclasses import dataclass

from buildsage.contracts.pipeline import FailedJob, RepositoryRef, WorkflowJob
from buildsage.contracts.protocols import GitHubClient


@dataclass(frozen=True, slots=True)
class CollectedJobs:
    """The jobs of one run, split by outcome.

    Attributes:
        failed_jobs: Every job whose conclusion is ``failure``, in the order GitHub returned
            them, each with its failed steps. These are the jobs to investigate.
        other_jobs: Every other job (successful, cancelled, skipped, still running). They are
            not investigated. The report may list them.
    """

    failed_jobs: tuple[FailedJob, ...]
    other_jobs: tuple[WorkflowJob, ...]


class JobCollector:
    """Find the failed jobs of a workflow run.

    Args:
        client: Read-only GitHub gateway.
    """

    def __init__(self, client: GitHubClient) -> None:
        self._client = client

    def collect(self, repository: RepositoryRef, run_id: int) -> CollectedJobs:
        """Return the failed jobs of a run and, separately, the other jobs.

        No cap is applied: every failed job is returned (FR-03.8).

        Raises:
            NotFoundError: The run does not exist.
            GitHubError: Any other client failure propagates unchanged.
        """
        jobs = self._client.list_jobs(repository, run_id)
        failed = tuple(FailedJob.from_workflow_job(j) for j in jobs if j.is_failure)
        other = tuple(j for j in jobs if not j.is_failure)
        return CollectedJobs(failed_jobs=failed, other_jobs=other)


__all__ = ["CollectedJobs", "JobCollector"]
