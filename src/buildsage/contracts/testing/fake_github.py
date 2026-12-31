"""A fake GitHub client that replays run, job and log fixtures. It never touches the network."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from buildsage.common.errors import BuildSageError, NotFoundError
from buildsage.contracts.pipeline import RepositoryRef, WorkflowJob, WorkflowRun


class FakeGitHubClient:
    """In-memory ``GitHubClient`` with scriptable errors.

    Args:
        runs: Runs to serve, newest first.
        jobs: Jobs per run ID.
        logs: Log bytes per job ID, or an error to raise for that job's log.
        errors: Error to raise for every call of an operation. Keys are ``get_workflow_run``,
            ``list_workflow_runs``, ``list_jobs``, ``download_job_log`` and
            ``download_repository_archive``.
        archives: Archive bytes per ``(owner/name, ref)``, or an error to raise for it.

    Attributes:
        requests: Every call as ``(operation, repository, id)``. Property tests use it to show
            that rejected input produced zero requests.
    """

    def __init__(
        self,
        *,
        runs: Sequence[WorkflowRun] = (),
        jobs: Mapping[int, Sequence[WorkflowJob]] | None = None,
        logs: Mapping[int, bytes | BuildSageError] | None = None,
        errors: Mapping[str, BuildSageError] | None = None,
        archives: Mapping[tuple[str, str], bytes | BuildSageError] | None = None,
    ) -> None:
        self._runs = tuple(runs)
        self._jobs = {k: tuple(v) for k, v in (jobs or {}).items()}
        self._logs = dict(logs or {})
        self._errors = dict(errors or {})
        self._archives = dict(archives or {})
        self.archive_requests: list[tuple[str, str]] = []
        self.requests: list[tuple[str, str, int | None]] = []

    def _enter(self, operation: str, repository: RepositoryRef, ident: int | None) -> None:
        self.requests.append((operation, repository.full_name, ident))
        if operation in self._errors:
            raise self._errors[operation]

    def get_workflow_run(self, repository: RepositoryRef, run_id: int) -> WorkflowRun:
        """Return the run, or raise ``NotFoundError``."""
        self._enter("get_workflow_run", repository, run_id)
        for run in self._runs:
            if run.run_id == run_id and run.repository.full_name == repository.full_name:
                return run
        msg = f"workflow run {run_id} not found"
        raise NotFoundError(msg)

    def list_workflow_runs(
        self, repository: RepositoryRef, *, conclusion: str | None = "failure", limit: int = 20
    ) -> tuple[WorkflowRun, ...]:
        """Return up to ``limit`` runs of the repository with the given conclusion."""
        self._enter("list_workflow_runs", repository, None)
        matching = [
            r
            for r in self._runs
            if r.repository.full_name == repository.full_name
            and (conclusion is None or r.conclusion == conclusion)
        ]
        return tuple(matching[: max(limit, 0)])

    def list_jobs(self, repository: RepositoryRef, run_id: int) -> tuple[WorkflowJob, ...]:
        """Return every job of the run, or raise ``NotFoundError`` for an unknown run."""
        self._enter("list_jobs", repository, run_id)
        if run_id not in self._jobs:
            msg = f"workflow run {run_id} not found"
            raise NotFoundError(msg)
        return self._jobs[run_id]

    def download_job_log(self, repository: RepositoryRef, job_id: int) -> bytes:
        """Return the scripted log bytes, or raise the scripted error or ``NotFoundError``."""
        self._enter("download_job_log", repository, job_id)
        entry = self._logs.get(job_id)
        if entry is None:
            msg = f"log for job {job_id} not found"
            raise NotFoundError(msg, details={"reason": "unavailable"})
        if isinstance(entry, BuildSageError):
            raise entry
        return entry

    def download_repository_archive(
        self, repository: RepositoryRef, ref: str, *, max_bytes: int
    ) -> bytes:
        """Return the scripted archive (at most ``max_bytes + 1`` bytes), or raise the error."""
        if max_bytes < 1:
            msg = "max_bytes must be positive"
            raise ValueError(msg)
        self.archive_requests.append((repository.full_name, ref))
        self._enter("download_repository_archive", repository, None)
        entry = self._archives.get((repository.full_name, ref))
        if entry is None:
            msg = f"archive for {repository.full_name} at {ref} not found"
            raise NotFoundError(msg, details={"reason": "unavailable"})
        if isinstance(entry, BuildSageError):
            raise entry
        return entry[: max_bytes + 1]
