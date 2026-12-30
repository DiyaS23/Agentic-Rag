"""Task 12.5: deterministic chunk IDs and the metadata stored with every chunk.

``chunk_id = "kc_" + sha256(doc_id, section path, part)[:24]``. It does not depend on the version
or the content, so re-ingesting a changed document updates the same IDs and stale ones are
deleted. The embedding text is the title, the section path and the section text.

ChromaDB metadata values must be text, numbers or booleans. Categories are stored as one boolean
key per category (``cat_unit_test`` ...) so they can be filtered.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Final

from buildsage.contracts.enums import FailureCategory
from buildsage.knowledge_rag.models import Chunk, KnowledgeDocument

MetadataValue = str | int | float | bool
CATEGORY_KEY_PREFIX: Final = "cat_"
SECTION_SEPARATOR: Final = " > "


def category_key(category: FailureCategory | str) -> str:
    """The metadata key of one category, for example ``cat_unit_test``."""
    value = category.value if isinstance(category, FailureCategory) else category
    return f"{CATEGORY_KEY_PREFIX}{value}"


def make_chunk_id(doc_id: str, section_path: tuple[str, ...], part: int) -> str:
    """Stable ID of a chunk: the same document, section and part always give the same ID."""
    canonical = json.dumps(
        [doc_id, list(section_path), part], ensure_ascii=True, separators=(",", ":")
    )
    return "kc_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def content_hash(text: str) -> str:
    """SHA-256 of a chunk's text, for change detection and integrity checks."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedding_text(title: str, section_path: tuple[str, ...], text: str) -> str:
    """The text that is embedded: title, section path and section text."""
    return f"{title}\n{SECTION_SEPARATOR.join(section_path)}\n\n{text}"


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """Everything the index stores for one chunk."""

    chunk_id: str
    doc_id: str
    text: str
    embedding_text: str
    metadata: dict[str, MetadataValue]


def build_record(doc: KnowledgeDocument, chunk: Chunk, embedding_model: str) -> ChunkRecord:
    """Build the index record of one chunk."""
    metadata: dict[str, MetadataValue] = {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "kb_doc_type": doc.doc_type,
        "doc_type": doc.contract_doc_type,
        "categories": ",".join(c.value for c in doc.categories),
        "section": chunk.section,
        "section_path": json.dumps(list(chunk.section_path)),
        "part": chunk.part,
        "version": doc.version,
        "status": doc.status,
        "source_path": doc.source_path,
        "embedding_model": embedding_model,
        "content_hash": content_hash(chunk.text),
    }
    for category in FailureCategory:
        metadata[category_key(category)] = category in doc.categories
    return ChunkRecord(
        chunk_id=make_chunk_id(doc.doc_id, chunk.section_path, chunk.part),
        doc_id=doc.doc_id,
        text=chunk.text,
        embedding_text=embedding_text(doc.title, chunk.section_path, chunk.text),
        metadata=metadata,
    )


def build_records(
    doc: KnowledgeDocument, chunks: list[Chunk], embedding_model: str
) -> list[ChunkRecord]:
    """Build the records of all chunks of a document."""
    return [build_record(doc, chunk, embedding_model) for chunk in chunks]
