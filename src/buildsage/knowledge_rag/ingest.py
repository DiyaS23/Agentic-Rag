"""Task 12.7: the ingestion pipeline: load, validate, chunk, build metadata, embed, index.

Idempotent: ingesting the same corpus twice gives the same chunk IDs, texts and metadata as
ingesting it once (property 14). Invalid documents are rejected with a reason and reported. They
never stop the run.
"""

from __future__ import annotations

from pathlib import Path

from buildsage.contracts.protocols import Embedder
from buildsage.knowledge_rag.chunking import chunk_sections, completeness_warnings, split_sections
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.loader import load_corpus
from buildsage.knowledge_rag.metadata import ChunkRecord, build_records
from buildsage.knowledge_rag.models import (
    IngestionReport,
    IngestionWarning,
    KnowledgeDocument,
    RawDocument,
)
from buildsage.knowledge_rag.validation import validate_documents


def build_corpus_records(
    documents: list[KnowledgeDocument], embedding_model: str, config: KnowledgeRagConfig
) -> tuple[dict[str, list[ChunkRecord]], list[IngestionWarning]]:
    """Chunk validated documents and build their index records."""
    records: dict[str, list[ChunkRecord]] = {}
    warnings: list[IngestionWarning] = []
    for doc in documents:
        sections = split_sections(doc.body)
        warnings.extend(completeness_warnings(doc, sections))
        chunks = chunk_sections(doc.doc_id, sections, config)
        records[doc.doc_id] = build_records(doc, chunks, embedding_model)
    return records, warnings


def ingest_documents(
    raws: list[RawDocument],
    index: KnowledgeIndex,
    embedder: Embedder,
    config: KnowledgeRagConfig,
    *,
    source: str = "<memory>",
    reset: bool = False,
    prune_missing: bool = False,
) -> IngestionReport:
    """Validate, chunk, embed and index already-loaded files.

    Raises:
        EmbeddingUnavailableError: The embedder failed. The index is unchanged.
        IndexBuildError: The index could not be written, or the model changed without ``reset``.
    """
    accepted, rejected = validate_documents(raws, config)
    records, warnings = build_corpus_records(accepted, embedder.model_name, config)
    stats = index.ingest(records, embedder, reset=reset, prune_missing=prune_missing)
    return IngestionReport(
        source=source,
        embedding_model=embedder.model_name,
        documents_found=len(raws),
        accepted=tuple(d.doc_id for d in accepted),
        rejected=tuple(rejected),
        warnings=tuple(warnings),
        chunks_indexed=stats.chunks_indexed,
        chunks_removed=stats.chunks_removed,
        documents_removed=stats.documents_removed,
        index_chunk_count=stats.chunk_count,
    )


def ingest_directory(
    source: Path,
    index: KnowledgeIndex,
    embedder: Embedder,
    config: KnowledgeRagConfig,
    *,
    reset: bool = False,
    prune_missing: bool = False,
) -> IngestionReport:
    """Load ``source`` from disk and ingest it. See :func:`ingest_documents`."""
    return ingest_documents(
        load_corpus(source),
        index,
        embedder,
        config,
        source=str(source),
        reset=reset,
        prune_missing=prune_missing,
    )
