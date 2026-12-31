"""Task 9.8: the Code RAG embedder, built from ``Settings.code_embedding_model``.

The adapter itself is shared (``buildsage.common.embedding``). Code RAG has its own instance and
its own model setting, separate from the Knowledge RAG.
"""

from __future__ import annotations

from buildsage.common.embedding import ModelLoader, SentenceTransformerEmbedder
from buildsage.common.settings import Settings
from buildsage.contracts.protocols import Embedder


def build_code_embedder(settings: Settings, *, model_loader: ModelLoader | None = None) -> Embedder:
    """Create the (lazy) code embedder. Nothing is loaded or downloaded until first use."""
    return SentenceTransformerEmbedder(
        settings.code_embedding_model,
        batch_size=settings.embed_batch_size,
        model_loader=model_loader,
    )


__all__ = ["build_code_embedder"]
