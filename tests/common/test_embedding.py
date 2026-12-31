"""Unit tests for the shared embedding adapter and the Code RAG factory (task 9.8)."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from buildsage.code_rag.embedding import build_code_embedder
from buildsage.common.embedding import SentenceTransformerEmbedder
from buildsage.common.errors import EmbeddingUnavailableError
from buildsage.common.settings import Settings
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.testing.fake_embedder import FakeEmbedder


class _Model:
    def __init__(self, dim: int = 3, rows: list[list[float]] | None = None) -> None:
        self.dim = dim
        self.rows = rows
        self.kwargs: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.kwargs.append(kwargs)
        return self.rows if self.rows is not None else [[1.0, 0.0, 0.0] for _ in texts]


def _embedder(
    model: _Model, loads: list[tuple[str, str]] | None = None
) -> SentenceTransformerEmbedder:
    def loader(name: str, device: str) -> _Model:
        if loads is not None:
            loads.append((name, device))
        return model

    return SentenceTransformerEmbedder("m", batch_size=4, model_loader=loader)


def test_importing_never_loads_sentence_transformers() -> None:
    code = (
        "import sys, buildsage.common.embedding, buildsage.code_rag.embedding as e;"
        "from buildsage.common.settings import Settings;"
        "e.build_code_embedder(Settings());"
        "assert 'sentence_transformers' not in sys.modules and 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_loading_is_lazy_and_happens_once_on_cpu() -> None:
    loads: list[tuple[str, str]] = []
    emb = _embedder(_Model(), loads)
    assert loads == []
    assert emb.model_name == "m"
    assert emb.dimension == 3
    emb.embed_batch(["a"])
    emb.embed_batch(["b"])
    assert loads == [("m", "cpu")]


def test_encode_options_and_batching() -> None:
    model = _Model()
    emb = _embedder(model)
    assert emb.embed_batch(["a", "b"]) == [[1.0, 0.0, 0.0]] * 2
    emb.embed_batch(["a"], batch_size=2)
    assert model.kwargs[0]["batch_size"] == 4
    assert model.kwargs[0]["normalize_embeddings"] is True
    assert model.kwargs[1]["batch_size"] == 2


def test_empty_input_does_not_load() -> None:
    loads: list[tuple[str, str]] = []
    assert _embedder(_Model(), loads).embed_batch([]) == []
    assert loads == []


def test_load_failure_is_typed() -> None:
    def loader(name: str, device: str) -> Any:
        raise OSError("boom")

    emb = SentenceTransformerEmbedder("m", model_loader=loader)
    with pytest.raises(EmbeddingUnavailableError):
        emb.embed_batch(["a"])
    with pytest.raises(EmbeddingUnavailableError):
        _ = emb.dimension


def test_encode_failure_wrong_count_and_non_finite_are_typed() -> None:
    class Failing(_Model):
        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            raise RuntimeError("x")

    with pytest.raises(EmbeddingUnavailableError):
        _embedder(Failing()).embed_batch(["a"])
    with pytest.raises(EmbeddingUnavailableError):
        _embedder(_Model(rows=[[1.0, 0.0, 0.0]])).embed_batch(["a", "b"])
    with pytest.raises(EmbeddingUnavailableError):
        _embedder(_Model(rows=[[float("nan"), 0.0, 0.0]])).embed_batch(["a"])


def test_invalid_dimension_is_typed() -> None:
    with pytest.raises(EmbeddingUnavailableError):
        _ = _embedder(_Model(dim=0)).dimension


def test_constructor_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="model_name"):
        SentenceTransformerEmbedder(" ")
    with pytest.raises(ValueError, match="batch_size"):
        SentenceTransformerEmbedder("m", batch_size=0)


def test_default_loader_passes_trust_remote_code_false(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Fake:
        def __init__(self, name: str, **kwargs: Any) -> None:
            seen["name"] = name
            seen.update(kwargs)

        def get_sentence_embedding_dimension(self) -> int:
            return 2

    module = type(sys)("sentence_transformers")
    module.SentenceTransformer = Fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    emb = SentenceTransformerEmbedder("some/model")
    assert emb.dimension == 2
    assert seen == {"name": "some/model", "device": "cpu", "trust_remote_code": False}


def test_missing_extra_names_the_shared_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingUnavailableError, match="--extra knowledge-embeddings"):
        SentenceTransformerEmbedder("m").embed_batch(["a"])


def test_code_factory_uses_code_settings() -> None:
    settings = Settings(code_embedding_model="code/model", embed_batch_size=7)
    emb = build_code_embedder(settings)
    assert isinstance(emb, Embedder)
    assert emb.model_name == "code/model"
    model = _Model()
    emb2 = build_code_embedder(settings, model_loader=lambda n, d: model)
    emb2.embed_batch(["a"])
    assert model.kwargs[0]["batch_size"] == 7


def test_fake_embedder_still_satisfies_the_protocol() -> None:
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(SentenceTransformerEmbedder("m"), Embedder)


@pytest.mark.slow
def test_real_model_reports_dimension_and_normalized_vectors() -> None:
    pytest.importorskip("sentence_transformers")
    emb = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    vectors = emb.embed_batch(["public class A {}"])
    assert len(vectors[0]) == emb.dimension == 384
    assert abs(sum(x * x for x in vectors[0]) - 1.0) < 1e-3
