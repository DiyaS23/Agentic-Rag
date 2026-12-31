"""Settings private to the Code-Aware RAG index (task 9.9).

Everything shared (embedding model, store path, batch size) comes from ``Settings``. This holds only
the index layout version and write sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

INDEX_VERSION: Final = "cidx-1"
COLLECTION_PREFIX: Final = "buildsage_code_"


@dataclass(frozen=True, slots=True)
class CodeRagConfig:
    """Index parameters.

    Attributes:
        index_version: Version of the index layout and chunk metadata. Bump it when either changes;
            an index with another version is rebuilt by ``CodeIndexer.ensure_index``.
        write_batch_size: Chunks per ChromaDB upsert.
        embed_batch_size: Texts per embedding batch.
    """

    index_version: str = INDEX_VERSION
    write_batch_size: int = 500
    embed_batch_size: int = 16

    def __post_init__(self) -> None:
        if not self.index_version.strip():
            raise ValueError("index_version must not be empty.")
        if self.write_batch_size < 1 or self.embed_batch_size < 1:
            raise ValueError("batch sizes must be positive.")
