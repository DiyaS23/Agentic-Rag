"""Task 9.8: the shared Sentence Transformers adapter for the ``Embedder`` protocol.

Each RAG builds its own instance with its own model name (``Settings.code_embedding_model`` or
``Settings.knowledge_embedding_model``). Code RAG uses this adapter.

* The model loads lazily, on the first call that needs it. Importing this module or constructing
  the adapter never imports ``sentence_transformers`` or touches the network.
* The first load downloads the model files unless they are cached. Set ``HF_HUB_OFFLINE=1`` to
  forbid network access.
* ``trust_remote_code`` is always ``False``. Changing that needs explicit approval.
* A failure to load or run the model raises ``EmbeddingUnavailableError``. Messages never contain
  model output or file contents.
* Vectors are L2-normalized, so cosine similarity is a dot product. No training or fine-tuning.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from buildsage.common.errors import EmbeddingUnavailableError

ModelLoader = Callable[[str, str], Any]
"""``loader(model_name, device)`` returns an object with ``encode`` and a dimension getter."""


def _default_loader(model_name: str, device: str) -> Any:
    try:
        from sentence_transformers import (  # type: ignore[import-not-found, unused-ignore]
            SentenceTransformer,
        )
    except ImportError as exc:
        msg = (
            "sentence-transformers is not installed. "
            "Install the extra: uv sync --extra knowledge-embeddings"
        )
        raise EmbeddingUnavailableError(msg) from exc
    return SentenceTransformer(model_name, device=device, trust_remote_code=False)


class SentenceTransformerEmbedder:
    """CPU embedder over a pre-trained Sentence Transformers model.

    Args:
        model_name: Hugging Face model id, for example ``BAAI/bge-small-en-v1.5``.
        batch_size: Default texts per batch.
        device: ``cpu`` (the project assumes no GPU).
        model_loader: Replaces the real model loader. Used by tests.
    """

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 16,
        device: str = "cpu",
        model_loader: ModelLoader | None = None,
    ) -> None:
        if not model_name.strip() or batch_size < 1:
            msg = "model_name must not be empty and batch_size must be positive"
            raise ValueError(msg)
        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._loader: ModelLoader = model_loader or _default_loader
        self._model: Any = None
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        """The configured model id (recorded in the index metadata)."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Vector length. Loads the model on first use.

        Raises:
            EmbeddingUnavailableError: The model cannot be loaded or reports no valid dimension.
        """
        if self._dimension is None:
            model = self._load()
            try:
                getter = (
                    getattr(model, "get_embedding_dimension", None)
                    or model.get_sentence_embedding_dimension
                )
                value = getter()
            except Exception as exc:
                msg = "the embedding model did not report its dimension"
                raise EmbeddingUnavailableError(msg) from exc
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                msg = "the embedding model reported an invalid dimension"
                raise EmbeddingUnavailableError(msg)
            self._dimension = value
        return self._dimension

    def _load(self) -> Any:
        if self._model is None:
            try:
                self._model = self._loader(self._model_name, self._device)
            except EmbeddingUnavailableError:
                raise
            except Exception as exc:
                msg = f"could not load the embedding model {self._model_name!r}"
                raise EmbeddingUnavailableError(msg, details={"model": self._model_name}) from exc
        return self._model

    def embed_batch(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        """Embed ``texts``: one normalized vector per text, in order.

        Raises:
            EmbeddingUnavailableError: The model cannot be loaded, fails while encoding, returns
                the wrong number of vectors, or returns non-finite numbers.
        """
        if not texts:
            return []
        model = self._load()
        size = batch_size if batch_size is not None else self._batch_size
        try:
            raw = model.encode(
                list(texts),
                batch_size=size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors: list[list[float]] = [[float(x) for x in row] for row in raw]
        except Exception as exc:
            msg = "the embedding model failed while encoding"
            raise EmbeddingUnavailableError(msg, details={"model": self._model_name}) from exc
        if len(vectors) != len(texts):
            msg = "the embedding model returned the wrong number of vectors"
            raise EmbeddingUnavailableError(msg)
        if any(not math.isfinite(x) for row in vectors for x in row):
            msg = "the embedding model returned non-finite numbers"
            raise EmbeddingUnavailableError(msg)
        return vectors


__all__ = ["ModelLoader", "SentenceTransformerEmbedder"]
