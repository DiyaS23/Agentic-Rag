"""Workflow run collector (FR-02).

Depends only on the ``GitHubClient`` protocol. The client is injected, so tests use a fake.
"""

from __future__ import annotations

from buildsage.common.errors import RunNotFailedError
from buildsage.contracts.pipeline import RepositoryRef, WorkflowRun
from buildsage.contracts.protocols import GitHubClient

FAILURE = "failure"


class RunCollector:
    """Discover failed workflow runs and load one run for investigation.

    Args:
        client: Read-only GitHub gateway.
        max_runs: Upper bound on runs returned by :meth:`list_failed_runs`
            (``Settings.github_max_runs``). Must be at least 1.
    """

    def __init__(self, client: GitHubClient, *, max_runs: int) -> None:
        if max_runs < 1:
            msg = "max_runs must be at least 1"
            raise ValueError(msg)
        self._client = client
        self._max_runs = max_runs

    def list_failed_runs(
        self, repo: RepositoryRef, limit: int | None = None
    ) -> tuple[WorkflowRun, ...]:
        """Return failed runs, newest first, at most ``min(limit, max_runs)``.

        The result is filtered and capped here as well, so a misbehaving client cannot return
        non-failed runs or more runs than requested. An empty result is normal.

        Raises:
            ValueError: ``limit`` is less than 1.
        """
        if limit is not None and limit < 1:
            msg = "limit must be at least 1"
            raise ValueError(msg)
        effective = self._max_runs if limit is None else min(limit, self._max_runs)
        runs = self._client.list_workflow_runs(repo, conclusion=FAILURE, limit=effective)
        failed = [run for run in runs if run.conclusion == FAILURE]
        return tuple(failed[:effective])

    def get_run(self, repo: RepositoryRef, run_id: int) -> WorkflowRun:
        """Return one run. ``NotFoundError`` from the client propagates."""
        return self._client.get_workflow_run(repo, run_id)

    def get_failed_run(self, repo: RepositoryRef, run_id: int) -> WorkflowRun:
        """Return a run that is ready to investigate.

        Raises:
            NotFoundError: The run does not exist.
            RunNotFailedError: The conclusion is not ``failure`` (``None`` while running).
        """
        run = self.get_run(repo, run_id)
        if run.conclusion != FAILURE:
            shown = run.conclusion if run.conclusion is not None else "none"
            msg = f"run {run_id} did not fail (conclusion: {shown})"
            raise RunNotFailedError(msg, conclusion=run.conclusion, details={"run_id": str(run_id)})
        return run
