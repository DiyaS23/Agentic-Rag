"""Task 12.6: the Sentence Transformers adapter, tested with a monkeypatched model."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from buildsage.common.errors import EmbeddingUnavailableError
from buildsage.contracts.protocols import Embedder
from buildsage.knowledge_rag.embedding import SentenceTransformerEmbedder


class FakeModel:
    """Stands in for a SentenceTransformer."""

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension
        self.encode_calls: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.encode_calls.append({"texts": texts, **kwargs})
        return [[float(len(t)), 0.0, 1.0, 0.5][: self.dimension] for t in texts]


def make(
    model: FakeModel | None = None, **kw: Any
) -> tuple[SentenceTransformerEmbedder, list[tuple[str, str]], FakeModel]:
    loaded: list[tuple[str, str]] = []
    fake = model or FakeModel()

    def loader(name: str, device: str) -> FakeModel:
        loaded.append((name, device))
        return fake

    return (
        SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", model_loader=loader, **kw),
        loaded,
        fake,
    )


def test_it_satisfies_the_embedder_protocol_and_reports_name_and_dimension() -> None:
    embedder, _, _ = make()
    assert isinstance(embedder, Embedder)
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.dimension == 4


def test_the_model_is_loaded_lazily_and_once_on_the_cpu() -> None:
    embedder, loaded, _ = make()
    assert loaded == []  # nothing is loaded by constructing it, or by reading the name
    assert embedder.model_name
    assert loaded == []
    embedder.embed_batch(["a"])
    embedder.embed_batch(["b"])
    _ = embedder.dimension
    assert loaded == [("BAAI/bge-small-en-v1.5", "cpu")]


def test_importing_the_module_and_building_the_adapter_never_imports_the_model_library() -> None:
    sys.modules.pop("sentence_transformers", None)
    import importlib

    importlib.reload(importlib.import_module("buildsage.knowledge_rag.embedding"))
    SentenceTransformerEmbedder("any-model")
    assert "sentence_transformers" not in sys.modules


def test_embedding_uses_batches_and_normalization() -> None:
    embedder, _, fake = make(batch_size=8)
    vectors = embedder.embed_batch(["one", "three"])
    assert vectors == [[3.0, 0.0, 1.0, 0.5], [5.0, 0.0, 1.0, 0.5]]
    call = fake.encode_calls[0]
    assert call["batch_size"] == 8
    assert call["normalize_embeddings"] is True
    assert call["show_progress_bar"] is False
    embedder.embed_batch(["x"], batch_size=2)
    assert fake.encode_calls[1]["batch_size"] == 2


def test_an_empty_batch_needs_no_model() -> None:
    embedder, loaded, _ = make()
    assert embedder.embed_batch([]) == []
    assert loaded == []


def test_a_load_failure_is_a_typed_error_without_internal_details() -> None:
    def loader(name: str, device: str) -> Any:
        raise OSError("secret path C:/private/model.bin")

    embedder = SentenceTransformerEmbedder("some/model", model_loader=loader)
    with pytest.raises(EmbeddingUnavailableError) as info:
        embedder.embed_batch(["x"])
    assert "private" not in str(info.value)
    assert isinstance(info.value.__cause__, OSError)
    assert info.value.retryable
    with pytest.raises(EmbeddingUnavailableError):
        _ = embedder.dimension


def test_an_encoding_failure_is_a_typed_error() -> None:
    class Broken(FakeModel):
        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            raise RuntimeError("out of memory")

    embedder, _, _ = make(Broken())
    with pytest.raises(EmbeddingUnavailableError, match="failed while encoding"):
        embedder.embed_batch(["x"])


def test_wrong_row_count_and_non_finite_numbers_are_rejected() -> None:
    class Short(FakeModel):
        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return [[1.0]]

    class Nan(FakeModel):
        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return [[float("nan")] for _ in texts]

    with pytest.raises(EmbeddingUnavailableError, match="wrong number"):
        make(Short())[0].embed_batch(["a", "b"])
    with pytest.raises(EmbeddingUnavailableError, match="non-finite"):
        make(Nan())[0].embed_batch(["a"])


def test_an_invalid_reported_dimension_is_rejected() -> None:
    with pytest.raises(EmbeddingUnavailableError, match="invalid dimension"):
        _ = make(FakeModel(dimension=0))[0].dimension


def test_missing_library_gives_an_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import fail
    embedder = SentenceTransformerEmbedder("some/model")
    with pytest.raises(EmbeddingUnavailableError, match="knowledge-embeddings"):
        embedder.embed_batch(["x"])


@pytest.mark.parametrize(("name", "size"), [("", 8), ("  ", 8), ("m", 0)])
def test_bad_arguments_are_rejected(name: str, size: int) -> None:
    with pytest.raises(ValueError, match="must"):
        SentenceTransformerEmbedder(name, batch_size=size)
