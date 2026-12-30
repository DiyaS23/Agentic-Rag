"""Types private to the Knowledge RAG.

These are internal types of one module. They do not cross a module boundary, so they are not part
of the shared contracts (design.md, note 3 of "SRS Items Flagged"). What leaves the module is a
``RetrievalResponse``.
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from buildsage.contracts.enums import FailureCategory

KbDocType = Literal["guide", "incident", "failure_pattern"]
DocStatus = Literal["active", "deprecated"]

KB_DOC_TYPES: Final[tuple[str, ...]] = ("guide", "incident", "failure_pattern")
DOC_STATUSES: Final[tuple[str, ...]] = ("active", "deprecated")
CATEGORY_VALUES: Final[tuple[str, ...]] = tuple(c.value for c in FailureCategory)
FRONT_MATTER_FIELDS: Final[frozenset[str]] = frozenset(
    {"doc_id", "title", "doc_type", "categories", "version", "error_signatures", "status"}
)
REQUIRED_FIELDS: Final[tuple[str, ...]] = ("doc_id", "title", "doc_type", "categories", "version")
CONTRACT_DOC_TYPE: Final[dict[str, str]] = {
    "guide": "doc",
    "failure_pattern": "doc",
    "incident": "incident",
}
"""Front matter ``doc_type`` to the two-valued document type of the shared contract."""

INCIDENT_SECTIONS: Final[tuple[str, ...]] = (
    "Symptoms",
    "Error Signature",
    "Root Cause",
    "Fix",
    "Verification",
    "Notes",
)
GUIDE_SECTIONS: Final[tuple[str, ...]] = ("Symptoms", "Causes", "Fixes", "Verification")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RawDocument(_Frozen):
    """A file as read from disk, before any parsing."""

    path: str
    text: str


class KnowledgeDocument(_Frozen):
    """A validated document."""

    doc_id: str
    title: str
    doc_type: KbDocType
    categories: tuple[FailureCategory, ...]
    version: int
    error_signatures: tuple[str, ...] = ()
    status: DocStatus = "active"
    body: str
    source_path: str

    @property
    def contract_doc_type(self) -> str:
        """``doc`` or ``incident``, as used by the shared contract."""
        return CONTRACT_DOC_TYPE[self.doc_type]


class Rejection(_Frozen):
    """A document that failed validation, with the reason."""

    path: str
    doc_id: str | None = None
    code: str
    message: str


class Section(_Frozen):
    """A heading-delimited part of a document body."""

    path: tuple[str, ...]
    text: str

    @property
    def label(self) -> str:
        """The heading path as text, for example ``Causes > Cause: Mock not injected``."""
        return " > ".join(self.path)


class Chunk(_Frozen):
    """A piece of one section. ``text`` is always a contiguous slice of the section text."""

    doc_id: str
    section_path: tuple[str, ...]
    part: int = Field(ge=0)
    text: str

    @property
    def section(self) -> str:
        """The heading path as text."""
        return " > ".join(self.section_path)


class IngestionWarning(_Frozen):
    """A non-fatal observation, for example a missing recommended section."""

    doc_id: str
    message: str


class IngestionReport(_Frozen):
    """What an ingestion run did."""

    source: str
    embedding_model: str
    documents_found: int
    accepted: tuple[str, ...] = ()
    rejected: tuple[Rejection, ...] = ()
    warnings: tuple[IngestionWarning, ...] = ()
    chunks_indexed: int = 0
    chunks_removed: int = 0
    documents_removed: tuple[str, ...] = ()
    index_chunk_count: int = 0

    @property
    def rejected_count(self) -> int:
        """Number of rejected documents."""
        return len(self.rejected)

    def summary(self) -> str:
        """A short human-readable summary."""
        lines = [
            f"source: {self.source}",
            f"embedding model: {self.embedding_model}",
            f"documents found: {self.documents_found}",
            f"accepted: {len(self.accepted)}",
            f"rejected: {len(self.rejected)}",
            f"chunks indexed: {self.chunks_indexed}",
            f"stale chunks removed: {self.chunks_removed}",
            f"chunks in index: {self.index_chunk_count}",
        ]
        lines.extend(f"  rejected {r.path}: {r.code} ({r.message})" for r in self.rejected)
        lines.extend(f"  warning {w.doc_id}: {w.message}" for w in self.warnings)
        return "\n".join(lines)
