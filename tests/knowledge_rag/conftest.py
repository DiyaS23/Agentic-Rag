"""Fixtures of the Knowledge RAG tests (Developer B). Everything runs offline with FakeEmbedder."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.ingest import ingest_directory
from buildsage.knowledge_rag.loader import load_corpus
from buildsage.knowledge_rag.models import IngestionReport, RawDocument

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "knowledge_base"
DATASET_DIR = ROOT / "datasets" / "dev_b"


@pytest.fixture(scope="session")
def knowledge_base_dir() -> Path:
    return KNOWLEDGE_BASE


@pytest.fixture(scope="session")
def raw_documents() -> list[RawDocument]:
    return load_corpus(KNOWLEDGE_BASE)


@pytest.fixture
def config() -> KnowledgeRagConfig:
    return KnowledgeRagConfig()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=64)


@pytest.fixture(scope="module")
def ingested(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[KnowledgeIndex, FakeEmbedder, IngestionReport]]:
    """The real knowledge base ingested once per test module into a temporary store."""
    embedder = FakeEmbedder(dimension=64)
    config = KnowledgeRagConfig()
    index = KnowledgeIndex(tmp_path_factory.mktemp("kstore") / "store", config)
    report = ingest_directory(KNOWLEDGE_BASE, index, embedder, config)
    yield index, embedder, report
    index.close()
