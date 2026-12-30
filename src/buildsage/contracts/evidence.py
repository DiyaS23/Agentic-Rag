"""Evidence contracts: references, items, citations, and deterministic evidence IDs.

Evidence enters the registry only from deterministic producers (collectors, the log preprocessor,
and the two retrievers). An ``evidence_id`` is a hash of the canonical reference, so registering
the same evidence twice gives the same ID, and a model can only cite IDs that already exist.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from buildsage.contracts.base import (
    CommitSha,
    ContractModel,
    EvidenceId,
    GitHubId,
    LineNumber,
    NonEmptyStr,
    RepositoryFullName,
    Sha256Hex,
    UnitFloat,
)
from buildsage.contracts.enums import CitationRole, SourceType

MAX_EVIDENCE_CONTENT_CHARS = 100_000


def _check_line_range(start: int, end: int) -> None:
    if end < start:
        msg = "end_line must be >= start_line"
        raise ValueError(msg)


class LogRef(ContractModel):
    """Points at lines of one job's raw log.

    The reference carries the workflow run, the job and the original line range, so every piece of
    log evidence traces back to its source. The evidence ID is derived from the whole reference.
    It is never derived from the content alone, so identical text at different places (or in
    different jobs) gets different IDs.

    Attributes:
        run_id: GitHub workflow run ID the job belongs to.
        job_id: GitHub job ID.
        step_name: Workflow step the lines belong to, when known.
        start_line: First line (1-based, in the raw log).
        end_line: Last line (inclusive).
        log_sha256: SHA-256 of the raw log. It identifies and checks the log content: the
            reference matches a re-fetched log only if the log is unchanged.
    """

    kind: Literal["log"] = "log"
    run_id: GitHubId
    job_id: GitHubId
    step_name: str | None = Field(default=None, max_length=256)
    start_line: LineNumber
    end_line: LineNumber
    log_sha256: Sha256Hex

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _check_line_range(self.start_line, self.end_line)
        return self


class CodeRef(ContractModel):
    """Points at lines of one source file at one commit.

    Attributes:
        repository: ``owner/name`` of the repository.
        commit_sha: Commit the code was read at.
        path: Repository-relative POSIX path (no leading slash, no ``..``).
        start_line: First line (1-based).
        end_line: Last line (inclusive).
        symbol: Class or method name, when known.
    """

    kind: Literal["code"] = "code"
    repository: RepositoryFullName
    commit_sha: CommitSha
    path: NonEmptyStr = Field(max_length=1024)
    start_line: LineNumber
    end_line: LineNumber
    symbol: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _valid(self) -> Self:
        _check_line_range(self.start_line, self.end_line)
        parts = self.path.split("/")
        if self.path.startswith("/") or ".." in parts or "\\" in self.path or "\x00" in self.path:
            msg = "path must be a relative POSIX path without '..'"
            raise ValueError(msg)
        return self


class KnowledgeRef(ContractModel):
    """Points at a section of one knowledge document or incident record.

    Attributes:
        doc_id: Stable document identifier.
        section: Heading path or record field, when the chunk comes from one.
        version: Document version or content hash, when known.
    """

    kind: Literal["knowledge"] = "knowledge"
    doc_id: NonEmptyStr = Field(max_length=256)
    section: str | None = Field(default=None, max_length=512)
    version: str | None = Field(default=None, max_length=128)


EvidenceReference = Annotated[LogRef | CodeRef | KnowledgeRef, Field(discriminator="kind")]
"""Tagged union of every evidence reference type."""

_SOURCE_BY_KIND: dict[str, SourceType] = {
    "log": SourceType.LOG,
    "code": SourceType.CODE,
    "knowledge": SourceType.KNOWLEDGE,
}


def source_type_of(reference: LogRef | CodeRef | KnowledgeRef) -> SourceType:
    """Return the :class:`SourceType` that matches a reference's ``kind``."""
    return _SOURCE_BY_KIND[reference.kind]


def derive_evidence_id(reference: LogRef | CodeRef | KnowledgeRef) -> str:
    """Derive the deterministic evidence ID of ``reference``.

    The ID is ``"ev_"`` plus the first 24 hex digits of the SHA-256 of the canonical JSON of the
    reference (sorted keys, no whitespace). Equal references always give equal IDs, and references
    that differ in any field (run, job, step, line range, log hash, file, commit, document) give
    different IDs. The content of the evidence is deliberately not an input: use
    ``EvidenceItem.content_hash`` to check integrity.
    """
    canonical = json.dumps(
        reference.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return "ev_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def content_sha256(content: str) -> str:
    """SHA-256 of ``content`` encoded as UTF-8, as lowercase hex."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class EvidenceItem(ContractModel):
    """One registered piece of evidence.

    Build instances with :meth:`create`, which derives ``evidence_id``, ``source_type`` and
    ``content_hash``. Direct construction is validated: inconsistent values are rejected.

    Attributes:
        evidence_id: Deterministic ID of ``reference``.
        source_type: Matches the reference kind.
        reference: Pointer to the original source.
        content: Redacted excerpt that the reference points at.
        content_hash: SHA-256 of ``content``.
        relevance: Retrieval relevance (retrieved items only), 0 to 1.
        registered_by: Component that registered the item.
    """

    evidence_id: EvidenceId
    source_type: SourceType
    reference: EvidenceReference
    content: str = Field(max_length=MAX_EVIDENCE_CONTENT_CHARS)
    content_hash: Sha256Hex
    relevance: UnitFloat | None = None
    registered_by: NonEmptyStr = Field(max_length=128)

    @classmethod
    def create(
        cls,
        *,
        reference: LogRef | CodeRef | KnowledgeRef,
        content: str,
        registered_by: str,
        relevance: float | None = None,
    ) -> EvidenceItem:
        """Create an item with all derived fields filled in consistently."""
        return cls(
            evidence_id=derive_evidence_id(reference),
            source_type=source_type_of(reference),
            reference=reference,
            content=content,
            content_hash=content_sha256(content),
            relevance=relevance,
            registered_by=registered_by,
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.evidence_id != derive_evidence_id(self.reference):
            msg = "evidence_id does not match the reference"
            raise ValueError(msg)
        if self.source_type != source_type_of(self.reference):
            msg = "source_type does not match the reference kind"
            raise ValueError(msg)
        if self.content_hash != content_sha256(self.content):
            msg = "content_hash does not match the content"
            raise ValueError(msg)
        return self


class Citation(ContractModel):
    """A link from a claim to one registered evidence item.

    Attributes:
        evidence_id: ID of a registered evidence item. The validator rejects unknown IDs.
        role: ``supports``, ``contradicts`` or ``context``. Only ``supports`` counts as evidence.
        observed_excerpt: Text copied from the evidence. Required, and checked against the
            evidence content, for a ``confirmed_observation`` with role ``supports``.
    """

    evidence_id: EvidenceId
    role: CitationRole
    observed_excerpt: str | None = Field(default=None, min_length=1, max_length=4000)
