"""Task 10.1: the semantic code retriever over a real temp index of ``datasets/dev_a``.

Offline: ``FakeEmbedder``, a tmp ChromaDB store, no network.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from buildsage.code_rag.index import CodeIndex
from buildsage.code_rag.indexer import CodeIndexer
from buildsage.code_rag.registration import NAME, build_retriever, register
from buildsage.code_rag.retriever import CodeRetriever, build_where
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.common.errors import ConfigurationError, EmbeddingUnavailableError
from buildsage.common.retriever_registry import discover_retrievers
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.evidence import CodeRef
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.retrieval import (
    CodeFilters,
    KnowledgeFilters,
    RetrievalQuery,
    RetrievalResponse,
    Retriever,
)
from buildsage.contracts.testing.fake_embedder import FakeEmbedder

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"
REPO = "acme/orders"
OTHER_REPO = "acme/other"
SHA1 = "a" * 40
SHA2 = "b" * 40
TEXT = "NullPointerException in OrderService.createOrder customer getId"


class FailingEmbedder(FakeEmbedder):
    def embed_batch(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        raise EmbeddingUnavailableError("model not available")


class CrashingEmbedder(FakeEmbedder):
    def embed_batch(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        raise RuntimeError("boom")


@pytest.fixture
def index(tmp_path: Path) -> Iterator[CodeIndex]:
    idx = CodeIndex(tmp_path / "store")
    indexer = CodeIndexer(idx, FakeEmbedder())
    for repo, sha in ((REPO, SHA1), (REPO, SHA2), (OTHER_REPO, SHA1)):
        indexer.ensure_index(LocalDirectorySource(RepositoryRef.parse(repo), sha, APP))
    yield idx
    idx.close()


def query(
    text: str = TEXT,
    *,
    top_k: int = 5,
    min_relevance: float | None = None,
    repository: str | None = REPO,
    commit_sha: str | None = SHA1,
    **filters: object,
) -> RetrievalQuery:
    return RetrievalQuery(
        text=text,
        top_k=top_k,
        min_relevance=min_relevance,
        filters=CodeFilters(repository=repository, commit_sha=commit_sha, **filters),  # type: ignore[arg-type]
    )


def make(
    index: CodeIndex,
    *,
    tau_rel: float | None = None,
    tau_conf: float | None = None,
    embedder: FakeEmbedder | None = None,
) -> CodeRetriever:
    return CodeRetriever(index, embedder or FakeEmbedder(), tau_rel=tau_rel, tau_conf=tau_conf)


def revalidate(response: RetrievalResponse) -> None:
    RetrievalResponse.model_validate(response.model_dump())


# ------------------------------------------------------------------------------ happy path
def test_implements_protocol_and_every_result_has_code_ref(index: CodeIndex) -> None:
    retriever = make(index)
    assert isinstance(retriever, Retriever)
    response = retriever.retrieve(query(top_k=8))
    revalidate(response)
    assert response.status is RetrievalStatus.SUCCESS
    assert len(response.results) == 8
    assert response.embedding_model == "fake-embedder-v1"
    assert response.index_version
    for result in response.results:
        ref = result.evidence_ref
        assert isinstance(ref, CodeRef)
        assert (ref.repository, ref.commit_sha) == (REPO, SHA1)
        assert (ref.path, ref.start_line, ref.end_line) == (
            result.metadata.path,  # type: ignore[union-attr]
            result.metadata.start_line,  # type: ignore[union-attr]
            result.metadata.end_line,  # type: ignore[union-attr]
        )
        assert result.source_type is SourceType.CODE
        assert result.result_id == result.metadata.chunk_id  # type: ignore[union-attr]


def test_ranks_and_relevance_order(index: CodeIndex) -> None:
    response = make(index).retrieve(query(top_k=10))
    assert [r.rank for r in response.results] == list(range(1, 11))
    relevances = [r.relevance for r in response.results]
    assert relevances == sorted(relevances, reverse=True)
    assert all(0.0 <= v <= 1.0 for v in relevances)


def test_method_chunk_symbol_is_class_dot_method(index: CodeIndex) -> None:
    response = make(index).retrieve(query(top_k=100, chunk_kinds=("method",)))
    symbols = [r.evidence_ref.symbol for r in response.results]  # type: ignore[union-attr]
    assert any(s and "." in s for s in symbols)


def test_response_is_deterministic(index: CodeIndex) -> None:
    retriever = make(index)
    first = retriever.retrieve(query(top_k=20))
    assert retriever.retrieve(query(top_k=20)) == first


def test_ties_are_broken_by_result_id(index: CodeIndex) -> None:
    response = make(index).retrieve(query(top_k=100))
    pairs = [(r.relevance, r.result_id) for r in response.results]
    assert pairs == sorted(pairs, key=lambda p: (-p[0], p[1]))


# ------------------------------------------------------------------------------ top-k
def test_top_k_limits_results_and_is_a_prefix_of_larger_k(index: CodeIndex) -> None:
    retriever = make(index)
    small = retriever.retrieve(query(top_k=3)).results
    large = retriever.retrieve(query(top_k=10)).results
    assert len(small) == 3
    assert [r.result_id for r in small] == [r.result_id for r in large[:3]]


# ------------------------------------------------------------------------------ thresholds
def test_tau_rel_drops_low_results(index: CodeIndex) -> None:
    everything = make(index).retrieve(query(top_k=100))
    cut = everything.results[3].relevance
    assert cut > 0.0
    response = make(index, tau_rel=cut).retrieve(query(top_k=100))
    assert response.results
    assert all(r.relevance >= cut for r in response.results)
    assert len(response.results) < len(everything.results)
    assert response.thresholds_applied.tau_rel == cut


def test_tau_rel_above_everything_gives_no_relevant_results(index: CodeIndex) -> None:
    response = make(index, tau_rel=1.0).retrieve(query(text="zzz qqq unrelated"))
    revalidate(response)
    assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert response.results == ()
    assert response.embedding_model is not None


def test_min_relevance_overrides_configured_tau_rel(index: CodeIndex) -> None:
    retriever = make(index, tau_rel=1.0)
    assert retriever.retrieve(query()).status is RetrievalStatus.NO_RELEVANT_RESULTS
    response = retriever.retrieve(query(min_relevance=0.0))
    assert response.status is RetrievalStatus.SUCCESS
    assert response.thresholds_applied.tau_rel == 0.0


def test_low_confidence_when_best_below_tau_conf(index: CodeIndex) -> None:
    top = make(index).retrieve(query()).results[0].relevance
    low = make(index, tau_rel=0.0, tau_conf=min(1.0, top + 0.01)).retrieve(query())
    assert low.status is RetrievalStatus.LOW_CONFIDENCE
    assert low.results
    ok = make(index, tau_rel=0.0, tau_conf=top).retrieve(query())
    assert ok.status is RetrievalStatus.SUCCESS


def test_tau_conf_is_raised_to_the_query_tau_rel(index: CodeIndex) -> None:
    response = make(index, tau_rel=0.0, tau_conf=0.0).retrieve(query(min_relevance=0.0))
    assert response.thresholds_applied.tau_conf == 0.0
    raised = make(index, tau_conf=0.0).retrieve(query(min_relevance=0.01))
    assert raised.thresholds_applied.tau_conf == 0.01


def test_no_threshold_never_low_confidence(index: CodeIndex) -> None:
    response = make(index).retrieve(query(text="zzz"))
    assert response.status is RetrievalStatus.SUCCESS
    assert response.thresholds_applied.tau_rel is None


# ------------------------------------------------------------------------------ filters
def test_is_test_filter(index: CodeIndex) -> None:
    retriever = make(index)
    tests = retriever.retrieve(query(top_k=100, is_test=True)).results
    prod = retriever.retrieve(query(top_k=100, is_test=False)).results
    assert tests
    assert prod
    assert all(r.metadata.is_test for r in tests)  # type: ignore[union-attr]
    assert not any(r.metadata.is_test for r in prod)  # type: ignore[union-attr]
    assert not {r.result_id for r in tests} & {r.result_id for r in prod}


def test_chunk_kind_filter(index: CodeIndex) -> None:
    retriever = make(index)
    methods = retriever.retrieve(query(top_k=100, chunk_kinds=("method",))).results
    assert methods
    assert {r.metadata.chunk_kind for r in methods} == {"method"}  # type: ignore[union-attr]
    mixed = retriever.retrieve(query(top_k=100, chunk_kinds=("method", "class"))).results
    kinds = {r.metadata.chunk_kind for r in mixed}  # type: ignore[union-attr]
    assert kinds <= {"method", "class"}
    assert len(mixed) > len(methods)


def test_path_prefix_filter_is_applied_before_top_k(index: CodeIndex) -> None:
    prefix = "src/main/java/com/example/orders/repository/"
    response = make(index).retrieve(query(top_k=3, path_prefix=prefix))
    assert len(response.results) == 3
    assert all(r.metadata.path.startswith(prefix) for r in response.results)  # type: ignore[union-attr]


def test_combined_filters_and_empty_result(index: CodeIndex) -> None:
    retriever = make(index)
    response = retriever.retrieve(
        query(top_k=100, is_test=True, path_prefix="src/main/", chunk_kinds=("method",))
    )
    assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS
    revalidate(response)


def test_build_where() -> None:
    assert build_where(None) is None
    assert build_where(CodeFilters()) is None
    assert build_where(CodeFilters(is_test=False)) == {"is_test": False}
    assert build_where(CodeFilters(chunk_kinds=("b", "a"))) == {"chunk_kind": {"$in": ["a", "b"]}}
    assert build_where(CodeFilters(is_test=True, chunk_kinds=("a",))) == {
        "$and": [{"is_test": True}, {"chunk_kind": "a"}]
    }


# ------------------------------------------------------------------------------ scoping
def test_only_the_requested_snapshot_is_returned(index: CodeIndex) -> None:
    retriever = make(index)
    for repo, sha in ((REPO, SHA1), (REPO, SHA2), (OTHER_REPO, SHA1)):
        response = retriever.retrieve(query(top_k=100, repository=repo, commit_sha=sha))
        assert response.results
        for result in response.results:
            meta = result.metadata
            assert (meta.repository, meta.commit_sha) == (repo, sha)  # type: ignore[union-attr]
            assert (result.evidence_ref.repository, result.evidence_ref.commit_sha) == (  # type: ignore[union-attr]
                repo,
                sha,
            )


def test_unindexed_snapshot_is_an_error_not_other_results(index: CodeIndex) -> None:
    response = make(index).retrieve(query(commit_sha="c" * 40))
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.missing"
    assert response.results == ()


@pytest.mark.parametrize(
    "scope", [{"repository": None}, {"commit_sha": None}, {"repository": None, "commit_sha": None}]
)
def test_missing_scope_is_an_error(index: CodeIndex, scope: dict[str, None]) -> None:
    response = make(index).retrieve(query(**scope))  # type: ignore[arg-type]
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "retrieval.scope_required"
    no_filters = make(index).retrieve(RetrievalQuery(text="x"))
    assert no_filters.error is not None
    assert no_filters.error.code == "retrieval.scope_required"


def test_knowledge_filters_are_rejected(index: CodeIndex) -> None:
    response = make(index).retrieve(RetrievalQuery(text="x", filters=KnowledgeFilters()))
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "retrieval.invalid_filters"


# ------------------------------------------------------------------------------ errors
def test_incomplete_index_is_an_error(index: CodeIndex, monkeypatch: pytest.MonkeyPatch) -> None:
    meta = index._meta_path(REPO, SHA1)
    meta.write_text(meta.read_text().replace('"complete"', '"building"'))
    response = make(index).retrieve(query())
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.incomplete"
    revalidate(response)


def test_corrupt_sidecar_is_an_error(index: CodeIndex) -> None:
    index._meta_path(REPO, SHA1).write_text("{not json")
    response = make(index).retrieve(query())
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.corrupted"


def test_model_mismatch_is_an_error(index: CodeIndex) -> None:
    other = make(index, embedder=FakeEmbedder(model_name="other-model"))
    response = other.retrieve(query())
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.model_mismatch"


@pytest.mark.parametrize("embedder", [FailingEmbedder(), CrashingEmbedder()])
def test_failing_embedder_is_an_error(index: CodeIndex, embedder: FakeEmbedder) -> None:
    response = make(index, embedder=embedder).retrieve(query())
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "embedding.unavailable"
    assert response.results == ()
    revalidate(response)


def test_missing_store_is_an_error(tmp_path: Path) -> None:
    idx = CodeIndex(tmp_path / "nothing")
    try:
        response = make(idx).retrieve(query())
    finally:
        idx.close()
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.missing"


def test_chunks_without_a_valid_reference_are_omitted_and_counted(
    index: CodeIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    from buildsage.code_rag import retriever as module

    real = module.CodeRef
    calls = {"n": 0}

    def flaky(**kwargs: object) -> CodeRef:
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            kwargs["path"] = "../escape.java"
        return real(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "CodeRef", flaky)
    response = make(index).retrieve(query(top_k=100))
    assert response.omitted_without_reference == calls["n"] // 2 > 0
    assert len(response.results) + response.omitted_without_reference == calls["n"]
    assert [r.rank for r in response.results] == list(range(1, len(response.results) + 1))
    revalidate(response)


# ------------------------------------------------------------------------------ registration
def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        code_index_dir=tmp_path / "code", knowledge_index_dir=tmp_path / "know", **overrides
    )  # type: ignore[arg-type]


def test_registration_refuses_without_tau_rel(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as error:
        build_retriever(_settings(tmp_path))
    assert error.value.code == "config.threshold_missing"


def test_registration_builds_lazily_and_opens_nothing(tmp_path: Path) -> None:
    settings = _settings(tmp_path, code_tau_rel=0.4, code_tau_conf=0.6)
    retriever = build_retriever(settings)
    assert isinstance(retriever, CodeRetriever)
    assert not (tmp_path / "code").exists()


def test_register_adds_code_rag_to_the_registry() -> None:
    registry = discover_retrievers()
    assert NAME == "code_rag"
    assert registry.names(SourceType.CODE) == ("code_rag",)
    with pytest.raises(ConfigurationError, match="CODE_TAU_REL"):
        registry.build_for(SourceType.CODE, load_settings(env_file=None))


def test_register_function_is_importable_without_chromadb() -> None:
    import subprocess

    code = (
        "import buildsage.code_rag.registration as r, buildsage.code_rag.retriever, sys; "
        "print('chromadb' in sys.modules, 'sentence_transformers' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "False False"
    assert callable(register)
