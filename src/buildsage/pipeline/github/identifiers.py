"""Pre-request guard for repository and run/job identifiers (task 6.2).

The repository grammar lives in :class:`buildsage.contracts.pipeline.RepositoryRef`
and is not duplicated here. Everything in this module is pure: no network, no client.
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import ValidationError

from buildsage.common.errors import EvidenceValidationError
from buildsage.contracts.pipeline import RepositoryRef

# 39 (owner) + 1 (slash) + 100 (name); anything longer cannot be valid.
_MAX_REPOSITORY_LENGTH: Final = 140
# Largest signed 64-bit integer; 19 decimal digits.
MAX_GITHUB_ID: Final = 2**63 - 1
_MAX_ID_DIGITS: Final = len(str(MAX_GITHUB_ID))


class InvalidIdentifierError(EvidenceValidationError):
    """A repository, run or job identifier failed validation before any request was built."""

    default_code = "validation.invalid_identifier"
    component = "github"
    http_status = 422


def parse_repository(value: str) -> RepositoryRef:
    """Parse ``owner/name`` into a :class:`RepositoryRef`.

    Raises:
        InvalidIdentifierError: ``value`` is not a string or not a valid repository identifier.
    """
    if not isinstance(value, str) or len(value) > _MAX_REPOSITORY_LENGTH:
        raise InvalidIdentifierError(
            "Invalid repository identifier; expected owner/name.",
            details={"field": "repository"},
        )
    try:
        return RepositoryRef.parse(value)
    except ValidationError:
        raise InvalidIdentifierError(
            "Invalid repository identifier; expected owner/name.",
            details={"field": "repository"},
        ) from None


def parse_github_id(value: int | str, *, kind: Literal["run", "job"]) -> int:
    """Validate a run or job ID as an integer in ``1..2**63-1``.

    Accepts an ``int`` or a string of ASCII digits only. Rejects ``bool``, zero,
    negatives, signed or whitespace-padded strings, and overlong values.

    Raises:
        InvalidIdentifierError: ``value`` is not a valid identifier.
    """
    field = f"{kind}_id"
    error = InvalidIdentifierError(
        f"Invalid {kind} identifier; expected a positive integer.",
        details={"field": field},
    )
    if isinstance(value, bool):
        raise error
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        if not value.isascii() or not value.isdigit() or len(value) > _MAX_ID_DIGITS:
            raise error
        number = int(value)
    else:
        raise error
    if not 1 <= number <= MAX_GITHUB_ID:
        raise error
    return number


__all__ = [
    "MAX_GITHUB_ID",
    "InvalidIdentifierError",
    "parse_github_id",
    "parse_repository",
]
