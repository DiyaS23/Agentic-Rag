"""Property test for repository and run/job identifier validation.

Feature: buildsage-requirements, Property 1: Repository identifier validation

**Validates: Requirements 1.3, 1.4, 26.8**
"""

from __future__ import annotations

import contextlib
import re
from typing import Literal

from hypothesis import given
from hypothesis import strategies as st

from buildsage.common.errors import NotFoundError
from buildsage.contracts.base import REPOSITORY_FULL_NAME_PATTERN
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from buildsage.pipeline.github.identifiers import (
    MAX_GITHUB_ID,
    InvalidIdentifierError,
    parse_github_id,
    parse_repository,
)

_GRAMMAR = re.compile(REPOSITORY_FULL_NAME_PATTERN)
_DOT_NAMES = {".", ".."}


def _oracle_accepts(value: str) -> bool:
    """The contract grammar plus the contract rule rejecting the names ``.`` and ``..``."""
    if _GRAMMAR.fullmatch(value) is None:
        return False
    return value.split("/", 1)[1] not in _DOT_NAMES


def _guarded_get_run(client: FakeGitHubClient, repository: str, run_id: int | str) -> bool:
    """Validate first, then call the client. Returns whether the client was reached."""
    try:
        ref = parse_repository(repository)
        rid = parse_github_id(run_id, kind="run")
    except InvalidIdentifierError:
        return False
    with contextlib.suppress(NotFoundError):  # the empty fake does not know the run
        client.get_workflow_run(ref, rid)
    return True


_VALID = st.from_regex(REPOSITORY_FULL_NAME_PATTERN, fullmatch=True)


@st.composite
def _near_miss(draw: st.DrawFn) -> str:
    base = draw(_VALID)
    kind = draw(
        st.sampled_from(
            [
                "mutate",
                "insert",
                "remove",
                "extra_slash",
                "pad",
                "dot_name",
                "long_owner",
                "long_name",
                "empty_part",
            ]
        )
    )
    owner, _, name = base.partition("/")
    if kind == "mutate" and base:
        i = draw(st.integers(0, len(base) - 1))
        return base[:i] + draw(st.characters()) + base[i + 1 :]
    if kind == "insert":
        i = draw(st.integers(0, len(base)))
        return base[:i] + draw(st.characters()) + base[i:]
    if kind == "remove" and base:
        i = draw(st.integers(0, len(base) - 1))
        return base[:i] + base[i + 1 :]
    if kind == "extra_slash":
        return draw(st.sampled_from(["/", "//"])) + base if draw(st.booleans()) else base + "/x"
    if kind == "pad":
        pad = draw(st.sampled_from([" ", "\n", "\t", "\x00", "\r\n"]))
        return pad + base if draw(st.booleans()) else base + pad
    if kind == "dot_name":
        return f"{owner}/{draw(st.sampled_from(['.', '..', '...']))}"
    if kind == "long_owner":
        return "a" * draw(st.integers(40, 60)) + "/" + name
    if kind == "long_name":
        return owner + "/" + "b" * draw(st.integers(101, 150))
    return draw(st.sampled_from([owner + "/", "/" + name, "/", ""]))


_REPOSITORIES = st.one_of(
    st.text(),
    st.text(alphabet=st.sampled_from(list("aZ09-_./ \n\x00")), max_size=60),
    _VALID,
    _near_miss(),
)


@given(value=_REPOSITORIES)
def test_repository_accepted_iff_grammar_and_rejected_makes_no_request(value: str) -> None:
    """Feature: buildsage-requirements, Property 1: Repository identifier validation."""
    client = FakeGitHubClient()
    expected = _oracle_accepts(value)

    reached = _guarded_get_run(client, value, 1)

    assert reached is expected
    if expected:
        assert parse_repository(value).full_name == value
        assert len(client.requests) == 1
        assert client.requests[0][1] == value
    else:
        assert client.requests == []


_IDS = st.one_of(
    st.integers(min_value=-(2**70), max_value=2**70),
    st.sampled_from([0, 1, MAX_GITHUB_ID, MAX_GITHUB_ID + 1, -1]),
    st.booleans(),
    st.text(),
    st.from_regex(r"[0-9]{1,22}", fullmatch=True),
    st.from_regex(r"[ +\-]?[0-9]{1,5}[ \n]?", fullmatch=True),
)


def _id_oracle(value: int | str) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 1 <= value <= MAX_GITHUB_ID
    if value.isascii() and value.isdigit():
        return 1 <= int(value) <= MAX_GITHUB_ID
    return False


@given(value=_IDS, kind=st.sampled_from(["run", "job"]))
def test_github_id_accepted_iff_positive_bounded_integer(
    value: int | str, kind: Literal["run", "job"]
) -> None:
    """Feature: buildsage-requirements, Property 1: Repository identifier validation (IDs)."""
    expected = _id_oracle(value)
    client = FakeGitHubClient()
    repo = "octo/repo"

    try:
        parsed = parse_github_id(value, kind=kind)
    except InvalidIdentifierError:
        assert not expected
        assert client.requests == []
        return

    assert expected
    assert parsed == int(value)
    _guarded_get_run(client, repo, value)
    assert [r[2] for r in client.requests] == [parsed]
