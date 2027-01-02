"""Typed application settings loaded from environment variables and an optional ``.env`` file.

Every value is configurable and documented in ``.env.example``. Secrets (the GitHub token) come
from the environment only, are held in a ``SecretStr`` and never appear in ``repr`` or
serialization.

Decision status of the defaults (see ``docs/decisions.md``):

* Embedding models (OD-7): ``BAAI/bge-small-en-v1.5`` for both RAGs is **provisionally approved,
  pending retrieval evaluation**. The settings hold only the model name. Nothing downloads or
  loads a model in Phase 1. Each RAG keeps its own model setting and its own index directory.
* ``*_tau_rel`` and ``*_tau_conf`` (OD-11) have **no default**. They are set from evaluation, and
  a retriever that needs one must refuse to run without it.
* Size limits and timeouts (OD-12, Q-15) are **provisional defaults approved for now, pending
  evaluation**. Every limit and timeout in the code base is read from this class. No other module
  defines one, so they can change without touching business logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from buildsage.common.errors import ConfigurationError

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_Threshold = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
_PositiveSeconds = Annotated[float, Field(gt=0.0, le=3600.0, allow_inf_nan=False)]
_TopK = Annotated[int, Field(ge=1, le=100)]


def is_local_host(url: str) -> bool:
    """Return whether ``url`` points at this machine (``localhost``, ``127.0.0.1`` or ``::1``)."""
    host = urlsplit(url).hostname
    return host is not None and host.lower() in _LOCAL_HOSTS


def _overlaps(first: Path, second: Path) -> bool:
    """Whether two paths are equal or one is inside the other (the RAG stores must be separate)."""
    a, b = first.resolve(), second.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


class Settings(BaseSettings):
    """All configuration for BuildSage. Field names map to upper-case environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        frozen=True,
        validate_default=True,
    )

    # --- GitHub ------------------------------------------------------------------------------
    github_token: SecretStr | None = Field(
        default=None,
        description="Read-only fine-grained token (Actions: read, Contents: read). Env only.",
    )
    github_api_base_url: str = Field(
        default="https://api.github.com",
        description="GitHub REST API base URL (configurable for Enterprise, Q-11). HTTPS only.",
    )
    github_timeout_s: _PositiveSeconds = 30.0
    github_max_retries: int = Field(default=3, ge=0, le=10)
    github_max_runs: int = Field(default=20, ge=1, le=100)

    # --- Ollama / LLM ------------------------------------------------------------------------
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Local Ollama endpoint. Non-local hosts are rejected unless allowed.",
    )
    allow_non_local_llm_host: bool = Field(
        default=False,
        description="Safety switch. Leave false: BuildSage sends no data off this machine.",
    )
    ollama_model: str = Field(
        default="qwen2.5:3b", min_length=1, description="Default model (OD-6)."
    )
    ollama_fallback_model: str | None = Field(
        default="qwen2.5:1.5b", description="Low-RAM fallback model (OD-6). Empty disables it."
    )
    llm_timeout_s: _PositiveSeconds = 120.0
    llm_max_tokens: int = Field(default=1024, ge=16, le=32768, description="Max output tokens.")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_health_timeout_s: _PositiveSeconds = Field(
        default=5.0, description="Timeout of the Ollama availability check."
    )
    llm_context_tokens: int = Field(
        default=4096, ge=512, le=131072, description="Model context window (num_ctx)."
    )

    prompt_min_useful_bytes: int = Field(
        default=64,
        ge=1,
        description="Smallest part of an evidence item worth keeping when it must be cut.",
    )

    # --- Retries ----------------------------------------------------------------------------
    retry_backoff_base_s: _PositiveSeconds = 0.5
    retry_backoff_max_s: _PositiveSeconds = 8.0

    # --- Embeddings -------------------------------------------------------------------------
    code_embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    knowledge_embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    embed_batch_size: int = Field(default=16, ge=1, le=512)

    # --- Retrieval --------------------------------------------------------------------------
    code_top_k: _TopK = 5
    knowledge_top_k: _TopK = 5
    code_tau_rel: _Threshold | None = Field(
        default=None, description="Code RAG relevance threshold. Set from evaluation (OD-11)."
    )
    code_tau_conf: _Threshold | None = Field(
        default=None, description="Code RAG low-confidence threshold. Must be >= code_tau_rel."
    )
    knowledge_tau_rel: _Threshold | None = Field(
        default=None, description="Knowledge RAG relevance threshold. Set from evaluation."
    )
    knowledge_tau_conf: _Threshold | None = Field(
        default=None, description="Knowledge RAG low-confidence threshold. >= knowledge_tau_rel."
    )

    # --- Size and step limits ---------------------------------------------------------------
    max_log_bytes: int = Field(default=10_000_000, ge=1_000)
    max_file_bytes: int = Field(default=1_000_000, ge=1_000)
    max_archive_bytes: int = Field(
        default=100_000_000, ge=1_000, description="Largest repository tarball downloaded."
    )
    max_archive_total_bytes: int = Field(
        default=500_000_000,
        ge=1_000,
        description="Largest total uncompressed size of the files in one repository tarball.",
    )
    max_archive_files: int = Field(
        default=20_000, ge=1, description="Most entries accepted in one repository tarball."
    )
    archive_download_timeout_s: _PositiveSeconds = Field(
        default=600.0,
        description="Wall-clock limit for one repository tarball download, across redirects.",
    )
    max_segments_per_job: int = Field(default=200, ge=1)
    max_jobs_per_investigation: int = Field(default=10, ge=1, le=100)
    max_steps: int = Field(default=50, ge=1, le=1000)
    node_timeout_s: _PositiveSeconds = 300.0

    # --- Logging and redaction --------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = False
    redaction_placeholder: str = Field(default="[REDACTED]", min_length=1, max_length=64)

    # --- Local storage ----------------------------------------------------------------------
    code_index_dir: Path = Path("data/chroma/code")
    knowledge_index_dir: Path = Path("data/chroma/knowledge")
    sqlite_path: Path = Path("data/buildsage.db")
    evidence_dir: Path = Path("data/evidence")
    source_cache_dir: Path = Path("data/source_cache")

    # ------------------------------------------------------------------------------------ checks
    @field_validator("github_api_base_url")
    @classmethod
    def _github_url_is_https_without_credentials(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme != "https" or not parts.hostname:
            msg = "must be an https URL"
            raise ValueError(msg)
        if parts.username or parts.password:
            msg = "must not contain credentials"
            raise ValueError(msg)
        return value.rstrip("/")

    @field_validator("ollama_base_url")
    @classmethod
    def _ollama_url_is_http(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            msg = "must be an http(s) URL"
            raise ValueError(msg)
        if parts.username or parts.password:
            msg = "must not contain credentials"
            raise ValueError(msg)
        return value.rstrip("/")

    @field_validator("ollama_fallback_model", mode="before")
    @classmethod
    def _empty_fallback_means_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("github_token", mode="before")
    @classmethod
    def _empty_token_means_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _cross_field_rules(self) -> Self:
        if not self.allow_non_local_llm_host and not is_local_host(self.ollama_base_url):
            msg = "ollama_base_url must be local (set allow_non_local_llm_host to override)"
            raise ValueError(msg)
        if self.llm_max_tokens >= self.llm_context_tokens:
            msg = "llm_max_tokens must be smaller than llm_context_tokens"
            raise ValueError(msg)
        if self.retry_backoff_max_s < self.retry_backoff_base_s:
            msg = "retry_backoff_max_s must be >= retry_backoff_base_s"
            raise ValueError(msg)
        if _overlaps(self.code_index_dir, self.knowledge_index_dir):
            msg = "code_index_dir and knowledge_index_dir must be separate, non-nested directories"
            raise ValueError(msg)
        for prefix in ("code", "knowledge"):
            rel = getattr(self, f"{prefix}_tau_rel")
            conf = getattr(self, f"{prefix}_tau_conf")
            if rel is not None and conf is not None and conf < rel:
                msg = f"{prefix}_tau_conf must be >= {prefix}_tau_rel"
                raise ValueError(msg)
        return self

    @property
    def prompt_token_budget(self) -> int:
        """Tokens available for the prompt: the context window minus the output reserve."""
        return self.llm_context_tokens - self.llm_max_tokens


def load_settings(*, env_file: str | Path | None = ".env", **overrides: object) -> Settings:
    """Load and validate settings once at startup.

    Args:
        env_file: ``.env`` path, or ``None`` to read the environment only.
        **overrides: Explicit values that win over the environment (used by tests).

    Returns:
        The validated, immutable settings.

    Raises:
        ConfigurationError: A value is invalid. The message names the fields and reasons and
            never echoes the offending values, so a mistyped secret is not leaked.
    """
    try:
        return Settings(_env_file=env_file, **overrides)  # type: ignore[arg-type]
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(p) for p in err['loc']) or 'settings'}: {err['msg']}"
            for err in exc.errors(include_input=False, include_url=False)
        ]
        raise ConfigurationError(
            "Invalid configuration: " + "; ".join(problems),
            details={"invalid_fields": str(len(problems))},
        ) from None
