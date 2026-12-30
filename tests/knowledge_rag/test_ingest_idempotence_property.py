"""Property 14: knowledge ingestion idempotence (task 12.8).

Feature: buildsage-requirements, Property 14: Knowledge ingestion idempotence

For generated corpora, ingesting twice gives the same chunk IDs, contents and metadata as ingesting
once, into a real ChromaDB store.
"""

from __future__ import annotations

from uuid import uuid4

from hypothesis import assume, given, settings

from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.ingest import ingest_documents
from buildsage.knowledge_rag.models import RawDocument
from tests.knowledge_rag.contract_registration import shared_store_directory
from tests.knowledge_rag.strategies import corpora

CONFIG = KnowledgeRagConfig(max_chunk_chars=400)


def _config() -> KnowledgeRagConfig:
    return KnowledgeRagConfig(max_chunk_chars=400, collection_name=f"idem-{uuid4().hex[:16]}")


def snapshot(index: KnowledgeIndex) -> list[tuple[str, str, tuple[tuple[str, object], ...]]]:
    return [(c.chunk_id, c.text, tuple(sorted(c.metadata.items()))) for c in index.stored_chunks()]


@settings(max_examples=100)
@given(corpus=corpora())
def test_ingesting_twice_equals_ingesting_once(corpus: list[RawDocument]) -> None:
    embedder = FakeEmbedder(dimension=16)
    root = shared_store_directory()  # one store, one short-lived collection per index
    once = KnowledgeIndex(root, _config())
    twice = KnowledgeIndex(root, _config())
    try:
        first = ingest_documents(corpus, once, embedder, CONFIG)
        assume(first.accepted)  # a corpus whose documents are all rejected has nothing to index
        ingest_documents(corpus, twice, embedder, CONFIG)
        before = snapshot(twice)
        report = ingest_documents(corpus, twice, embedder, CONFIG)
        assert snapshot(twice) == before == snapshot(once)
        assert report.chunks_removed == 0
        ids = [c[0] for c in before]
        assert len(ids) == len(set(ids))
        assert twice.info().chunk_count == once.info().chunk_count == len(ids)
    finally:
        once.drop()
        twice.drop()
