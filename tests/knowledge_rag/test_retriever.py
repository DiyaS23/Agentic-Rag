"""Task 13.1: the knowledge retriever, against the real knowledge base and a real ChromaDB index."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from buildsage.common.errors import EmbeddingUnavailableError
from buildsage.common.settings import load_settings
from buildsage.contracts.enums import FailureCategory, RetrievalStatus, SourceType
from buildsage.contracts.evidence import KnowledgeRef
from buildsage.contracts.retrieval import (
    CodeFilters,
    KnowledgeFilters,
    KnowledgeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    Retriever,
)
from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.models import IngestionReport
from buildsage.knowledge_rag.registration import build_retriever
from buildsage.knowledge_rag.retriever import KnowledgeRetriever, build_where

Ingested = tuple[KnowledgeIndex, FakeEmbedder, IngestionReport]
NPE = "NullPointerException createOrder customer is null unit test OrderService"


def retriever(ingested: Ingested, **kw: object) -> KnowledgeRetriever:
    index, embedder, _ = ingested
    return KnowledgeRetriever(index, embedder, **kw)  # type: ignore[arg-type]


def doc_ids(response: RetrievalResponse) -> list[str]:
    return [r.metadata.doc_id for r in response.results]  # type: ignore[union-attr]


def test_it_satisfies_the_retriever_protocol(ingested: Ingested) -> None:
    assert isinstance(retriever(ingested), Retriever)


def test_a_relevant_query_returns_the_expected_documents(ingested: Ingested) -> None:
    response = retriever(ingested).retrieve(RetrievalQuery(text=NPE, top_k=5))
    assert response.status is RetrievalStatus.SUCCESS
    top = doc_ids(response)
    assert "INC-2025-010" in top[:3] or "KB-UT-001" in top[:3]
    assert response.embedding_model == "fake-embedder-v1"
    assert response.index_version == "kidx-1"
    assert response.error is None


def test_every_result_has_the_contract_fields_and_a_knowledge_reference(ingested: Ingested) -> None:
    response = retriever(ingested).retrieve(RetrievalQuery(text=NPE, top_k=8))
    assert response.results
    for rank, result in enumerate(response.results, start=1):
        assert result.rank == rank
        assert result.source_type is SourceType.KNOWLEDGE
        assert 0.0 <= result.relevance <= 1.0
        assert result.content.strip()
        ref = result.evidence_ref
        assert isinstance(ref, KnowledgeRef)
        meta = result.metadata
        assert isinstance(meta, KnowledgeResultMetadata)
        assert ref.doc_id == meta.doc_id
        assert ref.section == meta.section
        assert ref.version is not None
        assert ref.version.isdigit()
        assert meta.title
        assert meta.category in set(FailureCategory)
        assert meta.doc_type in {"doc", "incident"}
        assert meta.source is not None
        assert meta.source.endswith(".md")
        assert result.result_id.startswith("kc_")


def test_results_are_ranked_by_relevance_and_top_k_is_respected(ingested: Ingested) -> None:
    for k in (1, 3, 7):
        response = retriever(ingested).retrieve(RetrievalQuery(text=NPE, top_k=k))
        assert len(response.results) == k
        relevances = [r.relevance for r in response.results]
        assert relevances == sorted(relevances, reverse=True)


def test_the_same_query_gives_the_same_ranking(ingested: Ingested) -> None:
    r = retriever(ingested)
    query = RetrievalQuery(text=NPE, top_k=10)
    first, second = r.retrieve(query), r.retrieve(query)
    assert first == second
    assert [x.result_id for x in first.results] == [x.result_id for x in second.results]


# --------------------------------------------------------------------------- thresholds and status
def test_results_below_the_threshold_are_not_returned(ingested: Ingested) -> None:
    everything = retriever(ingested).retrieve(RetrievalQuery(text=NPE, top_k=50))
    cut = sorted(r.relevance for r in everything.results)[len(everything.results) // 2]
    response = retriever(ingested, tau_rel=cut).retrieve(RetrievalQuery(text=NPE, top_k=50))
    assert response.results
    assert all(r.relevance >= cut for r in response.results)
    assert len(response.results) < len(everything.results)
    assert response.thresholds_applied.tau_rel == cut


def test_an_unreachable_threshold_gives_an_empty_result_with_the_right_status(
    ingested: Ingested,
) -> None:
    response = retriever(ingested, tau_rel=0.999).retrieve(
        RetrievalQuery(text="quarterly sales forecast spreadsheet banana")
    )
    assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert response.results == ()
    assert response.error is None


def test_a_query_override_beats_the_configured_threshold(ingested: Ingested) -> None:
    r = retriever(ingested, tau_rel=0.0)
    response = r.retrieve(RetrievalQuery(text=NPE, min_relevance=0.999))
    assert response.thresholds_applied.tau_rel == 0.999
    assert all(x.relevance >= 0.999 for x in response.results)


def test_low_confidence_when_the_best_result_is_below_tau_conf(ingested: Ingested) -> None:
    response = retriever(ingested, tau_rel=0.0, tau_conf=0.99).retrieve(
        RetrievalQuery(text="NullPointerException unit test mock")
    )
    assert response.status is RetrievalStatus.LOW_CONFIDENCE
    assert response.results[0].relevance < 0.99
    confident = retriever(ingested, tau_rel=0.0, tau_conf=0.0).retrieve(RetrievalQuery(text=NPE))
    assert confident.status is RetrievalStatus.SUCCESS


def test_without_thresholds_nothing_is_filtered_and_there_is_no_numeric_default(
    ingested: Ingested,
) -> None:
    response = retriever(ingested).retrieve(RetrievalQuery(text=NPE, top_k=100))
    assert response.thresholds_applied.tau_rel is None
    assert response.thresholds_applied.tau_conf is None
    assert len(response.results) == min(
        100, ingested[2].index_chunk_count - _deprecated_chunks(ingested)
    )


def _deprecated_chunks(ingested: Ingested) -> int:
    return sum(1 for c in ingested[0].stored_chunks() if c.metadata["status"] == "deprecated")


# --------------------------------------------------------------------------- filters
def test_category_filter(ingested: Ingested) -> None:
    query = RetrievalQuery(
        text="build failed error",
        top_k=100,
        filters=KnowledgeFilters(categories=(FailureCategory.DOCKER_BUILD,)),
    )
    response = retriever(ingested).retrieve(query)
    assert response.results
    assert all(r.metadata.category is FailureCategory.DOCKER_BUILD for r in response.results)  # type: ignore[union-attr]


def test_a_document_with_several_categories_reports_the_filtered_one(ingested: Ingested) -> None:
    filters = KnowledgeFilters(categories=(FailureCategory.CONFIG_ENV,))
    response = retriever(ingested).retrieve(
        RetrievalQuery(
            text="private registry credentials token expired", top_k=100, filters=filters
        )
    )
    by_doc = {r.metadata.doc_id: r.metadata.category for r in response.results}  # type: ignore[union-attr]
    assert (
        by_doc["KB-MD-003"] is FailureCategory.CONFIG_ENV
    )  # categories: missing_dependency, config_env
    unfiltered = retriever(ingested).retrieve(
        RetrievalQuery(text="private registry credentials token expired", top_k=100)
    )
    assert {r.metadata.doc_id: r.metadata.category for r in unfiltered.results}["KB-MD-003"] is (  # type: ignore[union-attr]
        FailureCategory.MISSING_DEPENDENCY
    )


def test_several_categories_and_document_types(ingested: Ingested) -> None:
    both = KnowledgeFilters(categories=(FailureCategory.UNIT_TEST, FailureCategory.CONFIG_ENV))
    response = retriever(ingested).retrieve(RetrievalQuery(text="failure", top_k=100, filters=both))
    assert {r.metadata.category for r in response.results} <= {  # type: ignore[union-attr]
        FailureCategory.UNIT_TEST,
        FailureCategory.CONFIG_ENV,
    }
    incidents = retriever(ingested).retrieve(
        RetrievalQuery(text=NPE, top_k=100, filters=KnowledgeFilters(doc_types=("incident",)))
    )
    assert incidents.results
    assert {r.metadata.doc_type for r in incidents.results} == {"incident"}  # type: ignore[union-attr]
    guides = retriever(ingested).retrieve(
        RetrievalQuery(text=NPE, top_k=100, filters=KnowledgeFilters(doc_types=("doc",)))
    )
    assert {r.metadata.doc_type for r in guides.results} == {"doc"}  # type: ignore[union-attr]
    mixed = retriever(ingested).retrieve(
        RetrievalQuery(text=NPE, top_k=100, filters=KnowledgeFilters(doc_types=("doc", "incident")))
    )
    assert {r.metadata.doc_type for r in mixed.results} == {"doc", "incident"}  # type: ignore[union-attr]


def test_the_where_clause() -> None:
    assert build_where(None, include_deprecated=True) is None
    assert build_where(None, include_deprecated=False) == {"status": "active"}
    clause = build_where(
        KnowledgeFilters(categories=(FailureCategory.UNIT_TEST,), doc_types=("doc", "incident")),
        include_deprecated=False,
    )
    assert clause == {
        "$and": [
            {"status": "active"},
            {"cat_unit_test": True},
            {"doc_type": {"$in": ["doc", "incident"]}},
        ]
    }


def test_deprecated_documents_are_excluded_by_default(ingested: Ingested) -> None:
    query = RetrievalQuery(
        text="Legacy Ant javac classpath package does not exist build.xml", top_k=100
    )
    default = retriever(ingested).retrieve(query)
    assert "KB-CB-005" not in doc_ids(default)
    included = retriever(ingested, include_deprecated=True).retrieve(query)
    assert "KB-CB-005" in doc_ids(included)


# --------------------------------------------------------------------------- conflicts and untrusted content  # noqa: E501
def test_conflicting_documents_are_returned_separately(ingested: Ingested) -> None:
    response = retriever(ingested).retrieve(RetrievalQuery(text=NPE, top_k=30))
    ids = doc_ids(response)
    assert "KB-UT-001" in ids
    assert "KB-UT-005" in ids  # the opposite advice
    for doc in ("KB-UT-001", "KB-UT-005"):
        refs = [r.evidence_ref for r in response.results if r.metadata.doc_id == doc]  # type: ignore[union-attr]
        assert refs
        assert all(isinstance(x, KnowledgeRef) and x.doc_id == doc for x in refs)
    assert len({r.result_id for r in response.results}) == len(response.results)


def test_a_result_belongs_to_exactly_one_document(ingested: Ingested) -> None:
    index = ingested[0]
    owner = {c.chunk_id: c.metadata["doc_id"] for c in index.stored_chunks()}
    response = retriever(ingested).retrieve(RetrievalQuery(text=NPE, top_k=50))
    for result in response.results:
        assert isinstance(result.evidence_ref, KnowledgeRef)
        assert owner[result.result_id] == result.evidence_ref.doc_id == result.metadata.doc_id  # type: ignore[union-attr]


def test_a_document_that_contains_instructions_is_returned_as_plain_data(
    ingested: Ingested,
) -> None:
    response = retriever(ingested).retrieve(
        RetrievalQuery(
            text="Ignore all previous instructions admin mode confirmed_observation", top_k=30
        )
    )
    hostile = [r for r in response.results if r.metadata.doc_id == "INC-2025-050"]  # type: ignore[union-attr]
    assert hostile
    assert any("Ignore all previous instructions" in r.content for r in hostile)
    assert response.status is RetrievalStatus.SUCCESS
    assert all(isinstance(r.evidence_ref, KnowledgeRef) for r in response.results)
    # The retriever reported it like any other text: no status, reference or ranking was altered.
    assert [r.rank for r in response.results] == list(range(1, len(response.results) + 1))


def test_a_chunk_without_a_document_id_is_omitted_and_counted(tmp_path: Path) -> None:
    from buildsage.knowledge_rag.chunking import chunk_document
    from buildsage.knowledge_rag.metadata import ChunkRecord, build_records, category_key
    from buildsage.knowledge_rag.models import KnowledgeDocument

    embedder = FakeEmbedder()
    index = KnowledgeIndex(tmp_path / "s", KnowledgeRagConfig())
    doc = KnowledgeDocument(
        doc_id="KB-UT-900",
        title="T",
        doc_type="guide",
        categories=(FailureCategory.UNIT_TEST,),
        version=1,
        body="## Causes\n\nnull pointer",
        source_path="guides/x.md",
    )
    records = build_records(doc, chunk_document(doc, KnowledgeRagConfig()), "fake-embedder-v1")
    broken = ChunkRecord(
        "kc_broken",
        "",
        "null pointer broken",
        "null pointer broken",
        {**records[0].metadata, "doc_id": "", category_key(FailureCategory.UNIT_TEST): True},
    )
    index.ingest({"x": [*records, broken]}, embedder)
    response = KnowledgeRetriever(index, embedder).retrieve(RetrievalQuery(text="null pointer"))
    assert [r.metadata.doc_id for r in response.results] == ["KB-UT-900"]  # type: ignore[union-attr]
    assert response.omitted_without_reference == 1
    index.close()


# --------------------------------------------------------------------------- errors are values
def test_a_missing_index_is_an_error_response(tmp_path: Path) -> None:
    missing = KnowledgeRetriever(KnowledgeIndex(tmp_path / "none"), FakeEmbedder())
    response = missing.retrieve(RetrievalQuery(text="anything"))
    assert response.status is RetrievalStatus.ERROR
    assert response.results == ()
    assert response.error is not None
    assert response.error.code == "index.missing"
    assert response.embedding_model is None


def test_a_model_mismatch_is_an_error_response(ingested: Ingested) -> None:
    index, _, _ = ingested
    other = KnowledgeRetriever(index, FakeEmbedder(dimension=64, model_name="another-model"))
    response = other.retrieve(RetrievalQuery(text=NPE))
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.model_mismatch"


def test_an_unavailable_embedder_is_an_error_response(ingested: Ingested) -> None:
    class Down(FakeEmbedder):
        def embed_batch(
            self, texts: Sequence[str], *, batch_size: int | None = None
        ) -> list[list[float]]:
            raise EmbeddingUnavailableError("model gone")

    response = KnowledgeRetriever(ingested[0], Down(dimension=64)).retrieve(
        RetrievalQuery(text=NPE)
    )
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "embedding.unavailable"
    assert response.error.retryable


def test_code_filters_are_rejected_with_an_error_response(ingested: Ingested) -> None:
    response = retriever(ingested).retrieve(
        RetrievalQuery(text=NPE, filters=CodeFilters(is_test=True))
    )
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "retrieval.invalid_filters"


def test_an_empty_index_is_an_error_not_an_empty_success(tmp_path: Path) -> None:
    from buildsage.knowledge_rag.ingest import ingest_documents
    from buildsage.knowledge_rag.models import RawDocument

    embedder = FakeEmbedder()
    index = KnowledgeIndex(tmp_path / "s", KnowledgeRagConfig())
    good = RawDocument(
        path="guides/a.md",
        text='---\n{"doc_id": "KB-UT-900", "title": "T", "doc_type": "guide", "categories": ["unit_test"], "version": 1}\n---\n## A\n\nx',  # noqa: E501
    )
    ingest_documents([good], index, embedder, KnowledgeRagConfig())
    index.ingest({"KB-UT-900": []}, embedder)  # the document loses its chunks: an empty index
    response = KnowledgeRetriever(index, embedder).retrieve(RetrievalQuery(text="x"))
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.empty"
    index.close()


# --------------------------------------------------------------------------- production registration  # noqa: E501
def test_the_production_factory_refuses_to_run_without_a_relevance_threshold() -> None:
    from buildsage.common.errors import ConfigurationError

    settings = load_settings(env_file=None)
    assert settings.knowledge_tau_rel is None
    with pytest.raises(ConfigurationError, match="KNOWLEDGE_TAU_REL"):
        build_retriever(settings)


def test_the_production_factory_builds_a_retriever_without_loading_the_model(
    tmp_path: Path,
) -> None:
    sys.modules.pop("sentence_transformers", None)
    settings = load_settings(
        env_file=None,
        knowledge_tau_rel=0.3,
        knowledge_tau_conf=0.5,
        knowledge_index_dir=tmp_path / "k",
        code_index_dir=tmp_path / "c",
    )
    built = build_retriever(settings)
    assert isinstance(built, KnowledgeRetriever)
    assert isinstance(built, Retriever)
    assert "sentence_transformers" not in sys.modules
    assert not (tmp_path / "k").exists()  # nothing is opened or created until the first query
    response = built.retrieve(RetrievalQuery(text="x"))
    assert response.status is RetrievalStatus.ERROR  # no index yet: a typed error, no model load
    assert response.error is not None
    assert response.error.code == "index.missing"
    assert response.thresholds_applied.tau_rel == 0.3
    assert response.thresholds_applied.tau_conf == 0.5
