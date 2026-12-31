"""Protocols for every external dependency and cross-module operation.

Components depend on these interfaces, never on concrete clients. Each protocol has a fake or stub
in ``buildsage.contracts.testing``.

Errors: the typed errors each method may raise are listed in its docstring under ``Raises``. They
are defined in :mod:`buildsage.common.errors`. This module does not import that package, so
``contracts`` stays free of dependencies on ``common``. A test checks that every error name
mentioned here exists.

Calls are synchronous (approved decision). Every method may block on the network, on disk or on
model inference, and none of them is safe to call directly from an ``async def`` handler: it would
stall FastAPI's event loop. The API layer must run them off the loop. It does this either by
running the investigation in a background worker thread (the planned runner, Q-5), or, for
short calls, with ``starlette.concurrency.run_in_threadpool`` or a plain ``def`` endpoint. LangGraph
calls synchronous nodes from worker threads, and Ollama serializes requests on a CPU laptop, so
async protocols would add complexity without a benefit. Implementations must therefore be
thread-safe for concurrent calls from different investigations, and every call has a timeout.
Not included yet: downloading a repository archive. That operation depends on decision OD-19
(how investigated code is fetched) and will be added with a minor schema version bump.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, Self, TypeVar, runtime_checkable

from pydantic import BaseModel, Field, model_validator

from buildsage.contracts.base import (
    CommitSha,
    ContractModel,
    NonEmptyStr,
    NonNegativeInt,
)
from buildsage.contracts.pipeline import RepositoryRef, WorkflowJob, WorkflowRun
from buildsage.contracts.retrieval import RetrievalResponse

ModelT = TypeVar("ModelT", bound=BaseModel)


@runtime_checkable
class GitHubClient(Protocol):
    """Read-only gateway to the GitHub REST API. It exposes GET operations only.

    Implementations validate repository identifiers before building a request, send timeouts on
    every call, retry only transient failures with backoff, and never include the token in an
    error.
    """

    def get_workflow_run(self, repository: RepositoryRef, run_id: int) -> WorkflowRun:
        """Return one workflow run.

        Raises:
            GitHubConfigError: The token is missing.
            RepositoryNotAccessibleError: The repository is missing or not readable.
            NotFoundError: The run does not exist.
            RateLimitedError: The rate limit is exhausted.
            GitHubTimeoutError: The request timed out.
            GitHubUpstreamError: GitHub returned a server error.
        """
        ...

    def list_workflow_runs(
        self, repository: RepositoryRef, *, conclusion: str | None = "failure", limit: int = 20
    ) -> tuple[WorkflowRun, ...]:
        """List recent runs, newest first, at most ``limit``. An empty result is normal.

        Raises:
            GitHubConfigError: The token is missing.
            RepositoryNotAccessibleError: The repository is missing or not readable.
            RateLimitedError: The rate limit is exhausted.
            GitHubTimeoutError: The request timed out.
            GitHubUpstreamError: GitHub returned a server error.
        """
        ...

    def list_jobs(self, repository: RepositoryRef, run_id: int) -> tuple[WorkflowJob, ...]:
        """Return every job of a run, whatever its status or conclusion.

        The job collector (Developer A) filters the jobs whose conclusion is ``failure`` and builds
        a ``FailedJob`` from each with ``FailedJob.from_workflow_job``.

        Raises:
            RepositoryNotAccessibleError: The repository is missing or not readable.
            NotFoundError: The run does not exist.
            RateLimitedError: The rate limit is exhausted.
            GitHubTimeoutError: The request timed out.
            GitHubUpstreamError: GitHub returned a server error.
        """
        ...

    def download_job_log(self, repository: RepositoryRef, job_id: int) -> bytes:
        """Return the raw log bytes of one job, unmodified.

        Raises:
            NotFoundError: The job or its log does not exist or has expired
                (``details['reason']`` says which).
            RepositoryNotAccessibleError: The repository is missing or not readable.
            RateLimitedError: The rate limit is exhausted.
            GitHubTimeoutError: The request timed out.
            GitHubUpstreamError: GitHub returned a server error.
        """
        ...

    def download_repository_archive(
        self, repository: RepositoryRef, ref: str, *, max_bytes: int
    ) -> bytes:
        """Return the gzip tarball of the repository at ``ref``, unmodified (read-only).

        At most ``max_bytes + 1`` bytes are returned. A result longer than ``max_bytes`` means the
        archive is over the limit, and the caller must reject it. Nothing is extracted or run.
        Added in schema version 1.1 (OD-19).

        A ``ref`` that is not a plain ref or SHA, or a ``max_bytes`` that is not positive, raises
        ``ValueError`` before any request.

        Raises:
            NotFoundError: The ref or archive does not exist or has expired.
            RepositoryNotAccessibleError: The repository is missing or not readable.
            RateLimitedError: The rate limit is exhausted.
            GitHubTimeoutError: The request timed out.
            GitHubUpstreamError: GitHub returned a server error.
        """
        ...


class SourceFileInfo(ContractModel):
    """A file in a source snapshot.

    Attributes:
        path: Repository-relative POSIX path.
        size_bytes: File size.
    """

    path: NonEmptyStr = Field(max_length=1024)
    size_bytes: NonNegativeInt


@runtime_checkable
class SourceProvider(Protocol):
    """Read-only access to one source snapshot (a repository at one commit).

    Implementations never run, compile or import the files. They reject absolute paths and ``..``
    segments, enforce size limits, and skip symlinks.
    """

    @property
    def repository(self) -> RepositoryRef:
        """The repository the snapshot belongs to."""
        ...

    @property
    def commit_sha(self) -> str:
        """The commit the snapshot was taken at."""
        ...

    def list_files(self) -> tuple[SourceFileInfo, ...]:
        """List the files in the snapshot.

        Raises:
            SourceProviderError: The snapshot cannot be read.
        """
        ...

    def read_file(self, path: str) -> bytes:
        """Return the bytes of one file.

        Raises:
            SourceProviderError: The path is unsafe, missing or over the size limit.
        """
        ...


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors with a pre-trained model. Each RAG owns its own instance."""

    @property
    def model_name(self) -> str:
        """Name and version of the embedding model (recorded in index metadata)."""
        ...

    @property
    def dimension(self) -> int:
        """Length of every vector."""
        ...

    def embed_batch(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        """Embed ``texts``. The result has one vector per text, in the same order.

        Raises:
            EmbeddingUnavailableError: The model cannot be loaded or run.
        """
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Thin client for the local LLM with structured output.

    The returned value is always a validated instance of ``schema``. Output that is not valid JSON
    or does not match the schema is an error, never a return value.
    """

    @property
    def model_name(self) -> str:
        """The model the client calls."""
        ...

    def generate_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[ModelT],
        timeout_s: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelT:
        """Generate output that conforms to ``schema``.

        Args:
            system: Trusted instructions.
            prompt: The user message, with untrusted data already framed by the prompt framer.
            schema: Pydantic model the output must match.
            timeout_s: Per-call timeout. ``None`` uses the configured default.
            max_tokens: Output token limit. ``None`` uses the configured default.

        Raises:
            LLMUnavailableError: The server is unreachable or the model is not installed.
            LLMTimeoutError: The call timed out after the allowed retries.
            LLMInvalidOutputError: The output was invalid after the allowed retries.
        """
        ...

    def is_available(self) -> bool:
        """Return whether the server answers and the configured model is installed."""
        ...


class CodeLookupQuery(ContractModel):
    """Exact lookup by symbol or path in one code index (no embeddings involved).

    At least one of ``class_name``, ``method_name`` and ``path`` must be set.
    """

    repository: RepositoryRef
    commit_sha: CommitSha
    class_name: str | None = Field(default=None, max_length=512)
    method_name: str | None = Field(default=None, max_length=512)
    path: str | None = Field(default=None, max_length=1024)
    top_k: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def _has_a_key(self) -> Self:
        if not (self.class_name or self.method_name or self.path):
            msg = "set at least one of class_name, method_name, path"
            raise ValueError(msg)
        return self


@runtime_checkable
class CodeLookup(Protocol):
    """Exact symbol and path lookup, offered by the code retriever next to ``Retriever``."""

    def lookup(self, query: CodeLookupQuery) -> RetrievalResponse:
        """Return the chunks that match the exact class, method or path.

        A lookup that finds nothing returns status ``no_relevant_results``. Failures return
        status ``error`` with an ``ErrorInfo``.
        """
        ...


class IndexBuildResult(ContractModel):
    """State of a code index after ``ensure_index``.

    Attributes:
        repository: Repository that was indexed.
        commit_sha: Commit that was indexed.
        index_version: Version of the index.
        embedding_model: Model the vectors come from.
        chunk_count: Number of chunks in the index.
        built: ``True`` if this call built the index, ``False`` if a complete one existed.
        skipped_files: Files left out, with reasons.
        status: ``complete`` only after every batch succeeded.
    """

    repository: RepositoryRef
    commit_sha: CommitSha
    index_version: NonEmptyStr = Field(max_length=256)
    embedding_model: NonEmptyStr = Field(max_length=256)
    chunk_count: NonNegativeInt
    built: bool
    skipped_files: tuple[NonEmptyStr, ...] = ()
    status: Literal["complete"] = "complete"


@runtime_checkable
class CodeIndexer(Protocol):
    """Builds, or finds, the code index for one repository and commit."""

    def ensure_index(self, source: SourceProvider) -> IndexBuildResult:
        """Make sure a complete index exists for ``source`` and describe it.

        A partial index is never reported as complete.

        Raises:
            SourceProviderError: The snapshot cannot be read.
            EmbeddingUnavailableError: The embedding model cannot be loaded or run.
            IndexBuildError: Building the index failed.
        """
        ...


__all__ = [
    "CodeIndexer",
    "CodeLookup",
    "CodeLookupQuery",
    "Embedder",
    "GitHubClient",
    "IndexBuildResult",
    "LLMClient",
    "SourceFileInfo",
    "SourceProvider",
]
