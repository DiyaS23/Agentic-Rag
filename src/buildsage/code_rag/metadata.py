"""Metadata builder and chunk IDs of the Code-Aware RAG pipeline (task 9.7).

Requirements 6.3, 6.5 and 6.7.

``build_chunk_record`` turns a ``CodeChunk`` into a ``ChunkRecord``: the chunk ID, the text to
store, the text to embed, the contract-valid ``CodeResultMetadata`` and the ``CodeRef`` that
evidence registration (task 10.1) uses. ``build_chunk_records`` does the same for a batch and
rejects duplicate chunk IDs.

Chunk ID: ``"code_" + sha256(canonical JSON)[:32]`` (37 characters, within the 256 limit of
``CodeResultMetadata.chunk_id`` and ``RetrievalResult.result_id``). The JSON is the list
``[repository full name, commit SHA, path, start_line, end_line, part]`` with no whitespace.
Only ``hashlib`` is used, so the ID is stable across runs, processes and ``PYTHONHASHSEED``.
The ID deliberately does not depend on the chunk text or the embedding model: re-embedding the
same snapshot with another model, or fixing the text normalisation, keeps the ID, so stored
references stay valid. A content hash can be added as a separate field if it is needed.
Because the commit SHA is part of the identity, the same file at two commits has two IDs.

Language mapping (``language_for``), by base name first, then by extension, case-sensitive:
``*.java`` -> ``java``; ``pom.xml`` and ``*.xml`` -> ``xml``; ``*.gradle`` -> ``groovy``;
``*.gradle.kts`` -> ``kotlin``; ``Dockerfile``, ``Dockerfile.*`` and ``*.dockerfile`` ->
``dockerfile``; ``*.yml`` and ``*.yaml`` -> ``yaml``; ``*.properties`` -> ``properties``.
Anything else (for example ``.dockerignore``, ``.env.example``) gives ``None``.

Embedding text: a metadata-only header (``path``, ``kind``, then ``class``, ``method`` and
``signature`` when present), a blank line, then the exact chunk text. Each header value is
cut to a fixed length and control characters are replaced by spaces, so the header is at most
``MAX_HEADER_CHARS`` characters and never carries instructions or line breaks inside a value.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from pydantic import ValidationError

from buildsage.code_rag.chunking import CodeChunk
from buildsage.contracts.base import COMMIT_SHA_PATTERN
from buildsage.contracts.evidence import CodeRef, derive_evidence_id
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.retrieval import CodeResultMetadata

CHUNK_ID_PREFIX: Final = "code_"
CHUNK_ID_HEX_CHARS: Final = 32
MAX_HEADER_CHARS: Final = 1024
_MAX_HEADER_VALUE_CHARS: Final = 300
_COMMIT_SHA_RE: Final = re.compile(COMMIT_SHA_PATTERN)
_CONTROL_RE: Final = re.compile(r"[\x00-\x1f\x7f]")


class ChunkMetadataError(ValueError):
    """Invalid input for the metadata builder. Messages never include file content."""


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """One chunk with everything the index and the retriever need.

    Attributes:
        chunk_id: Deterministic ID (see the module docstring).
        text: The exact chunk text.
        embedding_text: Metadata header followed by ``text``.
        metadata: Contract-valid retrieval metadata.
        code_ref: Evidence pointer with the same path and lines.
        embedding_model: Name of the model that embeds ``embedding_text``.
        index_version: Version of the index this record belongs to.
    """

    chunk_id: str
    text: str
    embedding_text: str
    metadata: CodeResultMetadata
    code_ref: CodeRef
    embedding_model: str
    index_version: str

    @property
    def evidence_id(self) -> str:
        """Evidence ID of ``code_ref``, as registered by the evidence registry."""
        return derive_evidence_id(self.code_ref)


def derive_chunk_id(
    repository: str,
    commit_sha: str,
    path: str,
    start_line: int,
    end_line: int,
    part: int | None,
) -> str:
    """Deterministic chunk ID from the identity fields only (not text, not embedding model)."""
    canonical = json.dumps(
        [repository, commit_sha, path, start_line, end_line, part],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return CHUNK_ID_PREFIX + digest[:CHUNK_ID_HEX_CHARS]


def language_for(path: str) -> str | None:
    """Language of a file from its base name and extension, or ``None`` if unknown."""
    name = path.rsplit("/", 1)[-1]
    if name == "Dockerfile" or name.startswith("Dockerfile.") or name.endswith(".dockerfile"):
        return "dockerfile"
    if name.endswith(".gradle.kts"):
        return "kotlin"
    if name.endswith(".gradle"):
        return "groovy"
    if name.endswith(".java"):
        return "java"
    if name.endswith(".xml"):
        return "xml"
    if name.endswith((".yml", ".yaml")):
        return "yaml"
    if name.endswith(".properties"):
        return "properties"
    return None


def _header_value(value: str) -> str:
    return _CONTROL_RE.sub(" ", value)[:_MAX_HEADER_VALUE_CHARS]


def build_embedding_text(chunk: CodeChunk) -> str:
    """Header (metadata only) followed by the exact chunk text."""
    lines = [f"path: {_header_value(chunk.path)}", f"kind: {_header_value(chunk.chunk_kind)}"]
    if chunk.class_name:
        lines.append(f"class: {_header_value(chunk.class_name)}")
    if chunk.method_name:
        lines.append(f"method: {_header_value(chunk.method_name)}")
    if chunk.signature:
        lines.append(f"signature: {_header_value(chunk.signature)}")
    header = "\n".join(lines)[:MAX_HEADER_CHARS]
    return f"{header}\n\n{chunk.text}"


def _validate_inputs(commit_sha: str, embedding_model: str, index_version: str) -> None:
    if not _COMMIT_SHA_RE.fullmatch(commit_sha):
        raise ChunkMetadataError("commit_sha must be 7 to 64 lowercase hex characters.")
    if not embedding_model.strip():
        raise ChunkMetadataError("embedding_model must not be empty.")
    if not index_version.strip():
        raise ChunkMetadataError("index_version must not be empty.")


def build_chunk_record(
    chunk: CodeChunk,
    *,
    repository: RepositoryRef,
    commit_sha: str,
    embedding_model: str,
    index_version: str,
) -> ChunkRecord:
    """Build the record of one chunk.

    Raises:
        ChunkMetadataError: The commit SHA, path, model name or index version is invalid.
    """
    _validate_inputs(commit_sha, embedding_model, index_version)
    if _CONTROL_RE.search(chunk.path):
        raise ChunkMetadataError("path must not contain control characters.")
    chunk_id = derive_chunk_id(
        repository.full_name, commit_sha, chunk.path, chunk.start_line, chunk.end_line, chunk.part
    )
    symbol = chunk.method_name or chunk.class_name
    try:
        code_ref = CodeRef(
            repository=repository.full_name,
            commit_sha=commit_sha,
            path=chunk.path,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            symbol=symbol,
        )
        metadata = CodeResultMetadata(
            chunk_id=chunk_id,
            repository=repository.full_name,
            commit_sha=commit_sha,
            path=chunk.path,
            language=language_for(chunk.path),
            chunk_kind=chunk.chunk_kind,
            class_name=chunk.class_name,
            method_name=chunk.method_name,
            signature=chunk.signature,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            is_test=chunk.is_test,
        )
    except ValidationError as exc:
        fields = sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]})
        raise ChunkMetadataError(
            f"Invalid chunk metadata in field(s): {', '.join(fields)}."
        ) from None
    return ChunkRecord(
        chunk_id=chunk_id,
        text=chunk.text,
        embedding_text=build_embedding_text(chunk),
        metadata=metadata,
        code_ref=code_ref,
        embedding_model=embedding_model,
        index_version=index_version,
    )


def build_chunk_records(
    chunks: Iterable[CodeChunk],
    *,
    repository: RepositoryRef,
    commit_sha: str,
    embedding_model: str,
    index_version: str,
) -> list[ChunkRecord]:
    """Build records for many chunks, in input order.

    Raises:
        ChunkMetadataError: An input is invalid, or two chunks have the same chunk ID.
    """
    records: list[ChunkRecord] = []
    seen: set[str] = set()
    for chunk in chunks:
        record = build_chunk_record(
            chunk,
            repository=repository,
            commit_sha=commit_sha,
            embedding_model=embedding_model,
            index_version=index_version,
        )
        if record.chunk_id in seen:
            raise ChunkMetadataError(f"Duplicate chunk_id {record.chunk_id}.")
        seen.add(record.chunk_id)
        records.append(record)
    return records
