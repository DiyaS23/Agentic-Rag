"""Unit tests for the repository and run/job identifier guard (task 6.2)."""

from __future__ import annotations

from typing import Any

import pytest

from buildsage.common.errors import EvidenceValidationError
from buildsage.pipeline.github.identifiers import (
    MAX_GITHUB_ID,
    InvalidIdentifierError,
    parse_github_id,
    parse_repository,
)


def test_valid_repository() -> None:
    ref = parse_repository("octo-org/my.repo_1")
    assert (ref.owner, ref.name, ref.full_name) == ("octo-org", "my.repo_1", "octo-org/my.repo_1")


@pytest.mark.parametrize(
    "value",
    [
        "",
        "/repo",
        "owner/",
        "/owner/repo",
        "owner/repo/",
        "owner/repo/extra",
        "owner",
        "owner/..",
        "a" * 40 + "/repo",
        "owner/" + "r" * 101,
        "own\u00e9r/repo",
        "owner/r\u00e9po",
        "\u0661\u0662/repo",
        "own er/repo",
        " owner/repo",
        "owner/repo ",
        "owner/repo\n",
        "owner/re\x00po",
        "ow\x00ner/repo",
    ],
)
def test_invalid_repository(value: str) -> None:
    with pytest.raises(InvalidIdentifierError):
        parse_repository(value)


def test_non_string_repository_rejected() -> None:
    bad: Any = 5
    with pytest.raises(InvalidIdentifierError):
        parse_repository(bad)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, 1), ("12", 12), (MAX_GITHUB_ID, MAX_GITHUB_ID), (str(MAX_GITHUB_ID), MAX_GITHUB_ID)],
)
@pytest.mark.parametrize("kind", ["run", "job"])
def test_valid_ids(value: int | str, expected: int, kind: Any) -> None:
    assert parse_github_id(value, kind=kind) == expected


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        0,
        -1,
        "0",
        "-1",
        "12a",
        " 12",
        "12 ",
        "+12",
        "",
        "1.5",
        "\u0661\u0662",
        "12\n",
        MAX_GITHUB_ID + 1,
        str(MAX_GITHUB_ID + 1),
        "9" * 5000,
        1.5,
        None,
    ],
)
def test_invalid_ids(value: Any) -> None:
    with pytest.raises(InvalidIdentifierError) as info:
        parse_github_id(value, kind="run")
    assert info.value.details == {"field": "run_id"}


def test_error_type_and_job_field() -> None:
    with pytest.raises(EvidenceValidationError) as info:
        parse_github_id(0, kind="job")
    assert isinstance(info.value, InvalidIdentifierError)
    assert info.value.details == {"field": "job_id"}


def test_errors_do_not_echo_long_input() -> None:
    long_value = "Z" * 10_000
    for call in (
        lambda: parse_repository(long_value),
        lambda: parse_repository("o/" + long_value),
        lambda: parse_github_id(long_value, kind="run"),
        lambda: parse_github_id("9" * 10_000, kind="job"),
    ):
        with pytest.raises(InvalidIdentifierError) as info:
            call()
        text = str(info.value) + repr(info.value.details)
        assert "ZZZZ" not in text
        assert "9999" not in text
        assert len(text) < 300
