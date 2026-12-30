"""Base class and shared field types for every contract model."""

from __future__ import annotations

from typing import Annotated, Final

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

REPOSITORY_FULL_NAME_PATTERN: Final = r"^[A-Za-z0-9-]{1,39}/[A-Za-z0-9._-]{1,100}$"
"""GitHub ``owner/name`` grammar (design.md, GitHub Integration Module)."""

SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
COMMIT_SHA_PATTERN: Final = r"^[0-9a-f]{7,64}$"
EVIDENCE_ID_PATTERN: Final = r"^ev_[0-9a-f]{24}$"
IDENTIFIER_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"


class ContractModel(BaseModel):
    """Base for all shared models: immutable and strict about unknown fields.

    Sequences are declared as ``tuple`` so that instances really are immutable and compare equal
    after a JSON round trip.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


def _reject_dot_names(value: str) -> str:
    name = value.split("/", 1)[1]
    if name in {".", ".."}:
        msg = "repository name must not be '.' or '..'"
        raise ValueError(msg)
    return value


RepositoryFullName = Annotated[
    str,
    StringConstraints(pattern=REPOSITORY_FULL_NAME_PATTERN),
    AfterValidator(_reject_dot_names),
]
Sha256Hex = Annotated[str, StringConstraints(pattern=SHA256_PATTERN)]
CommitSha = Annotated[str, StringConstraints(pattern=COMMIT_SHA_PATTERN)]
EvidenceId = Annotated[str, StringConstraints(pattern=EVIDENCE_ID_PATTERN)]
Identifier = Annotated[str, StringConstraints(pattern=IDENTIFIER_PATTERN)]
NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]
UnitFloat = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
LineNumber = Annotated[int, Field(ge=1)]
GitHubId = Annotated[int, Field(ge=1)]
NonNegativeInt = Annotated[int, Field(ge=0)]
HttpsUrl = Annotated[str, StringConstraints(pattern=r"^https://\S+$", max_length=2048)]

__all__ = [
    "COMMIT_SHA_PATTERN",
    "EVIDENCE_ID_PATTERN",
    "IDENTIFIER_PATTERN",
    "REPOSITORY_FULL_NAME_PATTERN",
    "SHA256_PATTERN",
    "AwareDatetime",
    "CommitSha",
    "ContractModel",
    "EvidenceId",
    "GitHubId",
    "HttpsUrl",
    "Identifier",
    "LineNumber",
    "NonEmptyStr",
    "NonNegativeInt",
    "RepositoryFullName",
    "Sha256Hex",
    "UnitFloat",
]
