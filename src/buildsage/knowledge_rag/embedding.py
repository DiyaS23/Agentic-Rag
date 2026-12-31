"""Task 12.6: the Knowledge RAG embedding adapter.

``SentenceTransformerEmbedder`` implements the shared ``Embedder`` protocol with a pre-trained
Sentence Transformers model on the CPU. It is configured on its own (``knowledge_embedding_model``),
separately from any code-embedding adapter.

* The model is loaded **lazily**, on the first call that needs it. Constructing the adapter, and
  importing this module, never imports ``sentence_transformers`` or touches the network.
* The first load downloads the model files from the Hugging Face hub unless they are cached. This
  is free. Set ``HF_HUB_OFFLINE=1`` after the first run to forbid network access.
* A failure to load or run the model raises ``EmbeddingUnavailableError``. The message never
  contains the model output or file contents.
* No training or fine-tuning. Vectors are L2-normalized, so cosine similarity is a dot product.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from buildsage.common.errors import EmbeddingUnavailableError

ModelLoader = Callable[[str, str], Any]
"""``loader(model_name, device)`` returns an object with ``encode`` and
``get_sentence_embedding_dimension``. Tests pass a fake loader."""


def _default_loader(model_name: str, device: str) -> Any:
    try:
        # Optional extra: CI installs without it, so mypy must not require it. ``unused-ignore``
        # keeps the comment valid where the extra is installed.
        from sentence_transformers import (  # type: ignore[import-not-found, unused-ignore]
            SentenceTransformer,
        )
    except ImportError as exc:
        msg = (
            "sentence-transformers is not installed. "
            "Install the extra: uv sync --extra knowledge-embeddings"
        )
        raise EmbeddingUnavailableError(msg) from exc
    return SentenceTransformer(model_name, device=device)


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
        self._loader = model_loader or _default_loader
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
            EmbeddingUnavailableError: The model cannot be loaded.
        """
        if self._dimension is None:
            model = self._load()
            try:
                # Newer versions renamed the method. Use the new name when it exists.
                getter = (
                    getattr(model, "get_embedding_dimension", None)
                    or model.get_sentence_embedding_dimension
                )
                value = getter()
            except Exception as exc:
                msg = "the embedding model did not report its dimension"
                raise EmbeddingUnavailableError(msg) from exc
            if not isinstance(value, int) or value < 1:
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
        """Embed ``texts``. One normalized vector per text, in the same order.

        Raises:
            EmbeddingUnavailableError: The model cannot be loaded or fails while encoding, or it
                returns the wrong number of vectors or non-finite numbers.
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
