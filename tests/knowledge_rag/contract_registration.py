"""Developer B registers the real Knowledge RAG retriever with the shared contract suites (13.3).

Owner: Developer B. Nothing in ``tests/contracts`` needs to change.

TEST-ONLY. This module only feeds the shared contract test suites (properties 11 and 12, integration
point I-1). The application does not load it. Production registration is
``src/buildsage/knowledge_rag/registration.py``.

The factory builds a real ``KnowledgeIndex`` (ChromaDB, in a temporary directory) from the given
corpus entries and the given ``FakeEmbedder``, and returns the real ``KnowledgeRetriever``. A chunk
becomes one index record, ``result_id`` equals the entry ID, and an entry without a reference is
stored with an empty document ID, so the retriever has to omit and count it.
"""

from __future__ import annotations

import atexit
import json
import shutil
import tempfile
import weakref
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from buildsage.contracts.enums import FailureCategory, SourceType
from buildsage.contracts.evidence import KnowledgeRef
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.retrieval import KnowledgeResultMetadata, Retriever
from buildsage.contracts.testing.stub_retrievers import CorpusEntry
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.metadata import (
    ChunkRecord,
    MetadataValue,
    category_key,
    content_hash,
)
from buildsage.knowledge_rag.retriever import KnowledgeRetriever
from tests.contracts.retriever_registry import register_retriever_factory

MODEL_NAME = "contract-suite"
_STORE: list[Path] = []


def shared_store_directory() -> Path:
    """One temporary store directory per test process, removed at exit."""
    if not _STORE:
        directory = Path(tempfile.mkdtemp(prefix="knowledge-contract-"))
        atexit.register(shutil.rmtree, directory, ignore_errors=True)
        _STORE.append(directory)
    return _STORE[0]


def entry_to_record(entry: CorpusEntry, embedding_model: str) -> ChunkRecord:
    """The index record of one stub corpus entry (one chunk per entry)."""
    meta = entry.metadata
    assert isinstance(meta, KnowledgeResultMetadata)
    ref = entry.evidence_ref
    doc_id = ref.doc_id if isinstance(ref, KnowledgeRef) else ""
    categories = [meta.category] if meta.category is not None else []
    metadata: dict[str, MetadataValue] = {
        "doc_id": doc_id,
        "title": meta.title or doc_id,
        "kb_doc_type": "incident" if meta.doc_type == "incident" else "guide",
        "doc_type": meta.doc_type,
        "categories": ",".join(c.value for c in categories),
        "section": meta.section or "Overview",
        "section_path": json.dumps([meta.section or "Overview"]),
        "part": 0,
        "version": 1,
        "status": "active",
        "source_path": meta.source or "",
        "embedding_model": embedding_model,
        "content_hash": content_hash(entry.content),
    }
    for category in FailureCategory:
        metadata[category_key(category)] = category in categories
    return ChunkRecord(
        chunk_id=entry.entry_id,
        doc_id=doc_id,
        text=entry.content,
        embedding_text=entry.content,  # the suite defines relevance on the content alone
        metadata=metadata,
    )


def _inert_chunk(embedding_model: str) -> ChunkRecord:
    """A deprecated chunk that retrieval never returns.

    The real retriever treats an empty index as an error (FR-09.8), while the shared suites also
    generate empty corpora and expect "no relevant results". An inert chunk keeps the index
    non-empty without adding a result. The empty-index error is tested separately.
    """
    record = entry_to_record(
        CorpusEntry(
            entry_id="inert",
            content="inert",
            evidence_ref=KnowledgeRef(doc_id="INERT-1"),
            metadata=KnowledgeResultMetadata(doc_id="INERT-1", doc_type="doc"),
        ),
        embedding_model,
    )
    return ChunkRecord(
        record.chunk_id,
        record.doc_id,
        record.text,
        record.embedding_text,
        {**record.metadata, "status": "deprecated"},
    )


def real_knowledge_retriever(
    *,
    corpus: Sequence[CorpusEntry],
    embedder: Embedder,
    tau_rel: float | None,
    tau_conf: float | None,
) -> Retriever:
    """Factory for the shared suites: a real ``KnowledgeRetriever`` over ``corpus``."""
    # One shared store directory, one short-lived collection per call. This keeps the property
    # suites fast: opening a new ChromaDB store for every generated example is the slow part.
    index = KnowledgeIndex(
        shared_store_directory(), KnowledgeRagConfig(collection_name=f"contract-{uuid4().hex[:16]}")
    )
    records = [entry_to_record(e, embedder.model_name) for e in corpus]
    index.ingest({"all": [*records, _inert_chunk(embedder.model_name)]}, embedder)
    retriever = KnowledgeRetriever(index, embedder, tau_rel=tau_rel, tau_conf=tau_conf)
    weakref.finalize(retriever, index.drop)
    return retriever


register_retriever_factory("knowledge_rag.real", SourceType.KNOWLEDGE, real_knowledge_retriever)
