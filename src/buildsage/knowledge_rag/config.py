"""Configuration of the Knowledge RAG that is specific to this module.

Everything that the shared ``Settings`` already holds (embedding model, store path, top-k,
thresholds, batch size) is read from there. This class holds only what is private to the Knowledge
RAG: chunking and validation bounds, and the collection name. All values are parameters, not
constants buried in the code, so a test or an evaluation run can change them.

Chunk size is a chunking setting that ``Settings`` does not have yet. Adding ``KNOWLEDGE_*`` fields
there is a shared-file change and is raised as an integration question in the Phase 2 report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from buildsage.common.settings import Settings

DEFAULT_COLLECTION: Final = "buildsage_knowledge"


@dataclass(frozen=True, slots=True)
class KnowledgeRagConfig:
    """Chunking, validation and index parameters.

    Attributes:
        max_chunk_chars: Largest chunk text. About 1,500 characters stay well inside the 512-token
            input limit of the default embedding model.
        max_document_chars: Largest accepted document body.
        max_title_chars: Longest accepted title.
        max_error_signatures: Most error signatures per document.
        max_signature_chars: Longest error signature.
        include_deprecated: Whether retrieval returns ``deprecated`` documents.
        collection_name: Name of the one ChromaDB collection (design: one collection).
        index_version: Version of the index layout. Bump when the stored metadata changes.
        embed_batch_size: Texts per embedding batch.
        metadata_replace_attempts: Tries of the atomic replace of the index metadata file. On
            Windows another process can hold a new file for a moment (``WinError 32``). This is a
            local file-system wait, not a network retry; moving it to ``Settings`` is proposed.
        metadata_replace_delay_s: First wait between those tries, in seconds (it grows linearly).
    """

    max_chunk_chars: int = 1500
    max_document_chars: int = 50_000
    max_title_chars: int = 200
    max_error_signatures: int = 20
    max_signature_chars: int = 500
    include_deprecated: bool = False
    collection_name: str = DEFAULT_COLLECTION
    index_version: str = "kidx-1"
    embed_batch_size: int = 16
    metadata_replace_attempts: int = 6
    metadata_replace_delay_s: float = 0.05

    def __post_init__(self) -> None:
        if self.metadata_replace_attempts < 1 or self.metadata_replace_delay_s < 0:
            msg = "metadata_replace_attempts must be positive and the delay not negative"
            raise ValueError(msg)
        if self.max_chunk_chars < 200:
            msg = "max_chunk_chars must be at least 200"
            raise ValueError(msg)
        if self.max_document_chars < 1 or self.embed_batch_size < 1:
            msg = "max_document_chars and embed_batch_size must be positive"
            raise ValueError(msg)

    @classmethod
    def from_settings(cls, settings: Settings) -> KnowledgeRagConfig:
        """Take the shared values from ``settings`` and keep the defaults for the rest."""
        return cls(embed_batch_size=settings.embed_batch_size)
