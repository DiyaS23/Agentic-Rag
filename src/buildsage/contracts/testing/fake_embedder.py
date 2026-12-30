"""A deterministic embedder for tests. No model download, no network, no GPU.

Each word maps to a fixed pseudo-random vector (from a hash of the word). A text is the normalized
sum of its word vectors, so texts that share words are similar. This is enough to exercise
retrieval ranking, thresholds and determinism. It says nothing about real embedding quality.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

_WORD = re.compile(r"[a-z0-9_]+")


def _word_vector(word: str, dimension: int) -> list[float]:
    digest = hashlib.shake_128(word.encode("utf-8")).digest(dimension)
    return [(b - 127.5) / 127.5 for b in digest]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors. Zero vectors give ``0.0``."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 0.0 if norm == 0.0 else dot / norm


def relevance_from_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Relevance in ``[0, 1]``: cosine similarity, clipped (design: ``1 - cosine_distance``)."""
    return min(1.0, max(0.0, cosine_similarity(a, b)))


class FakeEmbedder:
    """Deterministic ``Embedder`` implementation.

    Attributes:
        calls: Number of ``embed_batch`` calls, for assertions.
    """

    def __init__(self, dimension: int = 32, *, model_name: str = "fake-embedder-v1") -> None:
        if not 1 <= dimension <= 256:
            msg = "dimension must be between 1 and 256"
            raise ValueError(msg)
        self._dimension = dimension
        self._model_name = model_name
        self.calls = 0

    @property
    def model_name(self) -> str:
        """Name recorded in index metadata."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Length of every vector."""
        return self._dimension

    def embed_batch(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        """Embed ``texts`` deterministically. ``batch_size`` is accepted and ignored."""
        del batch_size
        self.calls += 1
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        total = [0.0] * self._dimension
        for word in _WORD.findall(text.lower()):
            for i, value in enumerate(_word_vector(word, self._dimension)):
                total[i] += value
        norm = math.sqrt(sum(v * v for v in total))
        return total if norm == 0.0 else [v / norm for v in total]
