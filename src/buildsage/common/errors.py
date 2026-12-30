"""Project-wide typed error hierarchy.

Every boundary (GitHub, Ollama, embeddings, indexes, persistence, validation) converts low-level
failures into one of these types, with context, at the boundary. Components map them to
:class:`~buildsage.contracts.observability.ErrorInfo` (graph state, agent outputs) or to an HTTP
status (API) in one consistent way.

Safety rules enforced here:

* ``message`` and ``details`` are redacted with the pattern layer of the redactor when the error is
  created, so a token that slips into a message never leaves this module.
* ``to_error_info`` redacts again and never includes ``details`` or the chained cause.
* Pass the underlying exception with ``raise NewError(...) from exc``. The cause stays available to
  debuggers through ``__cause__`` but is never copied into the message.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import ClassVar

from buildsage.common.redaction import Redactor
from buildsage.contracts.observability import ErrorInfo

_PATTERN_REDACTOR = Redactor()
_MAX_MESSAGE = 1000
_MAX_DETAIL_VALUE = 300


def _clean(text: str, limit: int) -> str:
    cleaned = _PATTERN_REDACTOR.redact_text(text)
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


class BuildSageError(Exception):
    """Base class for all BuildSage errors.

    Subclasses set the class attributes ``default_code``, ``component``, ``retryable`` and
    ``http_status``. Instances may override ``code`` and ``retryable``.

    Attributes:
        code: Stable machine-readable code.
        message: Safe human-readable message.
        component: Module that raised the error.
        retryable: Whether retrying later could succeed.
        details: Safe string key/value context (ids, counts, reasons). Never secrets.
    """

    default_code: ClassVar[str] = "internal"
    component: ClassVar[str] = "buildsage"
    retryable: bool = False
    http_status: ClassVar[int] = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        retryable: bool | None = None,
        details: Mapping[str, str] | None = None,
    ) -> None:
        self.message = _clean(message, _MAX_MESSAGE)
        super().__init__(self.message)
        self.code = code if code is not None else self.default_code
        if retryable is not None:
            self.retryable = retryable
        self.details: dict[str, str] = {
            _clean(str(k), 64): _clean(str(v), _MAX_DETAIL_VALUE)
            for k, v in (details or {}).items()
        }

    def __str__(self) -> str:
        return self.message

    def to_error_info(self) -> ErrorInfo:
        """Convert to the serializable, secret-free :class:`ErrorInfo` contract."""
        return ErrorInfo(
            code=self.code,
            message=_clean(self.message, _MAX_MESSAGE),
            component=self.component,
            retryable=self.retryable,
        )


# --------------------------------------------------------------------------- configuration
class ConfigurationError(BuildSageError):
    """Settings are missing or invalid, or a configured value breaks a safety rule."""

    default_code = "config.invalid"
    component = "config"


# --------------------------------------------------------------------------- GitHub
class GitHubError(BuildSageError):
    """Base class for GitHub integration failures."""

    default_code = "github.error"
    component = "github"
    http_status = 502


class GitHubConfigError(GitHubError):
    """The GitHub token is missing or unusable."""

    default_code = "github.config"
    http_status = 500


class RepositoryNotAccessibleError(GitHubError):
    """The repository does not exist or the token cannot read it (404 or 403)."""

    default_code = "github.repository_not_accessible"
    http_status = 404


class NotFoundError(GitHubError):
    """A workflow run, job, or log does not exist (or has expired; see ``details['reason']``)."""

    default_code = "github.not_found"
    http_status = 404


class RateLimitedError(GitHubError):
    """The GitHub API rate limit is exhausted.

    Attributes:
        reset_at: When the limit resets, if GitHub said so.
    """

    default_code = "github.rate_limited"
    retryable = True
    http_status = 429

    def __init__(
        self,
        message: str,
        *,
        reset_at: datetime | None = None,
        code: str | None = None,
        retryable: bool | None = None,
        details: Mapping[str, str] | None = None,
    ) -> None:
        merged = dict(details or {})
        if reset_at is not None:
            merged["reset_at"] = reset_at.isoformat()
        super().__init__(message, code=code, retryable=retryable, details=merged)
        self.reset_at = reset_at


class GitHubTimeoutError(GitHubError):
    """A GitHub request timed out."""

    default_code = "github.timeout"
    retryable = True
    http_status = 504


class GitHubUpstreamError(GitHubError):
    """GitHub returned a server error (5xx) or an unexpected response."""

    default_code = "github.upstream"
    retryable = True
    http_status = 502


class RunNotFailedError(GitHubError):
    """The requested workflow run did not fail, so there is nothing to investigate.

    Attributes:
        conclusion: The run's actual conclusion, if known.
    """

    default_code = "github.run_not_failed"
    http_status = 409

    def __init__(
        self,
        message: str,
        *,
        conclusion: str | None = None,
        code: str | None = None,
        retryable: bool | None = None,
        details: Mapping[str, str] | None = None,
    ) -> None:
        merged = dict(details or {})
        if conclusion is not None:
            merged["conclusion"] = conclusion
        super().__init__(message, code=code, retryable=retryable, details=merged)
        self.conclusion = conclusion


# --------------------------------------------------------------------------- source code
class SourceProviderError(BuildSageError):
    """A source snapshot could not be read safely (traversal, size limit, missing file)."""

    default_code = "source.error"
    component = "source"
    http_status = 502


# --------------------------------------------------------------------------- LLM
class LLMError(BuildSageError):
    """Base class for local LLM failures."""

    default_code = "llm.error"
    component = "llm"
    http_status = 502


class LLMUnavailableError(LLMError):
    """Ollama is not reachable or the configured model is not installed."""

    default_code = "llm.unavailable"
    retryable = True
    http_status = 503


class LLMTimeoutError(LLMError):
    """An LLM call exceeded its timeout."""

    default_code = "llm.timeout"
    retryable = True
    http_status = 504


class LLMInvalidOutputError(LLMError):
    """The model returned output that is not valid JSON or does not match the schema.

    The output itself is never put into the message because it is untrusted.
    """

    default_code = "llm.invalid_output"
    retryable = True
    http_status = 502


class PromptBudgetError(LLMError):
    """The fixed part of a prompt alone does not fit the configured context budget."""

    default_code = "llm.prompt_budget"
    http_status = 500


# --------------------------------------------------------------------------- embeddings and indexes
class EmbeddingUnavailableError(BuildSageError):
    """The embedding model could not be loaded or run."""

    default_code = "embedding.unavailable"
    component = "embedding"
    retryable = True
    http_status = 503


class VectorIndexError(BuildSageError):
    """Base class for vector-index failures."""

    default_code = "index.error"
    component = "index"
    http_status = 500


class IndexCorruptedError(VectorIndexError):
    """An index is missing, empty, or has inconsistent metadata (never report it as success)."""

    default_code = "index.corrupted"


class IndexBuildError(VectorIndexError):
    """Building an index failed. A partial index must never be marked complete."""

    default_code = "index.build_failed"
    retryable = True


# --------------------------------------------------------------------------- persistence
class PersistenceError(BuildSageError):
    """A SQLite or evidence-store operation failed."""

    default_code = "persistence.error"
    component = "persistence"
    http_status = 500


class EvidenceValidationError(BuildSageError):
    """Evidence or a contract failed deterministic validation."""

    default_code = "validation.failed"
    component = "validation"
    http_status = 422


__all__ = [
    "BuildSageError",
    "ConfigurationError",
    "EmbeddingUnavailableError",
    "EvidenceValidationError",
    "GitHubConfigError",
    "GitHubError",
    "GitHubTimeoutError",
    "GitHubUpstreamError",
    "IndexBuildError",
    "IndexCorruptedError",
    "LLMError",
    "LLMInvalidOutputError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "NotFoundError",
    "PersistenceError",
    "PromptBudgetError",
    "RateLimitedError",
    "RepositoryNotAccessibleError",
    "RunNotFailedError",
    "SourceProviderError",
    "VectorIndexError",
]
