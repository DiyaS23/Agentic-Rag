"""Unit tests for the typed error hierarchy (task 1.2)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from buildsage.common import errors
from buildsage.common.errors import (
    BuildSageError,
    ConfigurationError,
    GitHubTimeoutError,
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    NotFoundError,
    RateLimitedError,
    RunNotFailedError,
)
from buildsage.contracts.observability import ErrorInfo

TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" * 2


def _all_error_classes() -> list[type[BuildSageError]]:
    return [
        getattr(errors, name) for name in errors.__all__ if isinstance(getattr(errors, name), type)
    ]


def test_every_error_derives_from_base_and_has_a_unique_code() -> None:
    classes = _all_error_classes()
    assert len(classes) >= 18
    codes: dict[str, str] = {}
    for cls in classes:
        assert issubclass(cls, BuildSageError)
        if cls is BuildSageError:
            continue
        assert cls.default_code not in codes, f"{cls.__name__} duplicates {codes[cls.default_code]}"
        codes[cls.default_code] = cls.__name__


def test_design_error_names_exist() -> None:
    for name in (
        "GitHubConfigError",
        "RepositoryNotAccessibleError",
        "NotFoundError",
        "RateLimitedError",
        "GitHubTimeoutError",
        "GitHubUpstreamError",
        "RunNotFailedError",
        "EmbeddingUnavailableError",
    ):
        assert hasattr(errors, name)


def test_to_error_info_maps_fields() -> None:
    info = GitHubTimeoutError("GitHub did not answer").to_error_info()
    assert info == ErrorInfo(
        code="github.timeout", message="GitHub did not answer", component="github", retryable=True
    )


def test_retryable_flags() -> None:
    assert LLMUnavailableError("x").retryable
    assert LLMTimeoutError("x").retryable
    assert LLMInvalidOutputError("x").retryable
    assert RateLimitedError("x").retryable
    assert not NotFoundError("x").retryable
    assert not ConfigurationError("x").retryable
    assert NotFoundError("x", retryable=True).retryable


def test_http_status_mapping_is_consistent() -> None:
    assert RunNotFailedError("x").http_status == 409
    assert RateLimitedError("x").http_status == 429
    assert NotFoundError("x").http_status == 404
    assert LLMUnavailableError("x").http_status == 503


def test_context_is_preserved() -> None:
    reset = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    err = RateLimitedError("limit hit", reset_at=reset, details={"run_id": "42"})
    assert err.reset_at == reset
    assert err.details["run_id"] == "42"
    assert err.details["reset_at"] == reset.isoformat()
    assert RunNotFailedError("not failed", conclusion="success").details["conclusion"] == "success"


def test_cause_is_chained_but_not_copied_into_the_message() -> None:
    def fail() -> None:
        try:
            msg = "boom"
            raise ValueError(msg)
        except ValueError as exc:
            raise NotFoundError("run missing") from exc

    with pytest.raises(NotFoundError) as info:
        fail()
    assert isinstance(info.value.__cause__, ValueError)
    assert "boom" not in str(info.value)


def test_tokens_never_appear_in_message_details_or_error_info() -> None:
    err = NotFoundError(
        f"request with {TOKEN} failed password=hunter2", details={"url": f"https://x/?t={TOKEN}"}
    )
    info = err.to_error_info()
    for text in (
        str(err),
        err.message,
        info.message,
        *err.details.values(),
        info.model_dump_json(),
    ):
        assert TOKEN not in text
        assert "hunter2" not in text


def test_to_error_info_never_includes_details() -> None:
    err = NotFoundError("missing", details={"internal": "secret-path"})
    assert "secret-path" not in err.to_error_info().model_dump_json()


def test_long_messages_are_bounded() -> None:
    assert len(BuildSageError("x" * 5000).message) <= 1000


@pytest.mark.parametrize("cls", _all_error_classes())
def test_error_info_is_valid_for_every_class(cls: type[BuildSageError]) -> None:
    info = cls("something failed").to_error_info()
    assert info.code
    assert info.component
