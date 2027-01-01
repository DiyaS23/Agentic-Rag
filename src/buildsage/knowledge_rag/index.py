"""Task 12.7: the persistent ChromaDB knowledge index.

Design points (FR-08.6 to FR-08.10, FR-09.8, NFR-25.5):

* **One cosine collection** in the Knowledge RAG's own store directory. Nothing here knows about the
  Code-Aware RAG store.
* **Idempotent re-ingest.** Chunks are upserted by ``chunk_id``. Chunks of a re-ingested document
  that no longer exist are deleted, so ingesting twice gives the same index as ingesting once.
* **No silent partial index.** All embeddings are computed *before* the store is touched, so an
  embedding failure changes nothing. A small sidecar file ``index_meta.json`` records the embedding
  model, the dimension and a state. The state is ``building`` while writing and ``complete`` only
  at the end. A crash leaves ``building``, and reading such an index is an error until a new
  ingestion finishes.
* **Model mismatch detection.** The model name and dimension are recorded. Ingesting with another
  model without ``reset=True`` is refused, and so is querying with another model.
* **Missing, empty or corrupt** stores raise ``IndexCorruptedError``. They never return empty
  "success" results.
* Chroma is told never to embed text itself (``embedding_function=None``) and telemetry is off, so
  nothing is downloaded and nothing leaves the machine.

ChromaDB is imported lazily, so importing this module costs nothing.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from buildsage.common.errors import (
    EmbeddingUnavailableError,
    IndexBuildError,
    IndexCorruptedError,
)
from buildsage.contracts.protocols import Embedder
from buildsage.knowledge_rag.config import DEFAULT_COLLECTION, KnowledgeRagConfig
from buildsage.knowledge_rag.metadata import ChunkRecord, MetadataValue

META_FILE: Final = "index_meta.json"
_WRITE_BATCH: Final = 500


@dataclass(frozen=True, slots=True)
class IndexInfo:
    """What the sidecar file says about the index."""

    embedding_model: str
    dimension: int
    index_version: str
    state: str
    chunk_count: int


@dataclass(frozen=True, slots=True)
class IngestStats:
    """What one ``ingest`` call changed."""

    chunks_indexed: int
    chunks_removed: int
    documents_removed: tuple[str, ...]
    chunk_count: int


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """A chunk as stored, for tests and diagnostics."""

    chunk_id: str
    text: str
    metadata: Mapping[str, MetadataValue]


@dataclass(frozen=True, slots=True)
class QueryHit:
    """One nearest-neighbour hit. ``relevance`` is ``1 - cosine distance`` clipped to [0, 1]."""

    chunk_id: str
    text: str
    metadata: Mapping[str, Any]
    relevance: float


def _clip(value: float) -> float:
    return min(1.0, max(0.0, value))


def replace_with_retry(
    source: Path,
    target: Path,
    *,
    attempts: int,
    delay_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """``os.replace`` that retries a short while on ``PermissionError``.

    On Windows another process (an antivirus or search indexer) can hold a freshly written file
    for a moment, and the atomic replace then fails with ``WinError 32``. The wait grows linearly
    (``delay_s``, ``2 * delay_s``, ...). The last failure is raised unchanged. The values come from
    ``KnowledgeRagConfig``.
    """
    for attempt in range(1, attempts + 1):
        try:
            os.replace(source, target)
        except PermissionError:
            if attempt == attempts:
                raise
            sleep(delay_s * attempt)
        else:
            return


class KnowledgeIndex:
    """The Knowledge RAG's persistent vector index.

    Args:
        path: The store directory (``Settings.knowledge_index_dir``).
        config: Collection name and index version.
    """

    def __init__(self, path: Path, config: KnowledgeRagConfig | None = None) -> None:
        self._path = path
        self._config = config or KnowledgeRagConfig()
        self._client: Any = None

    @property
    def path(self) -> Path:
        """The store directory."""
        return self._path

    # ------------------------------------------------------------------------------ plumbing
    def _chroma(self) -> Any:
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                self._path.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self._path),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            except Exception as exc:
                msg = "could not open the knowledge store"
                raise IndexCorruptedError(msg, details={"path": str(self._path)}) from exc
        return self._client

    def close(self) -> None:
        """Release the store. Safe to call twice."""
        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if callable(close):
            close()

    def _collection(self, *, create: bool) -> Any:
        client = self._chroma()
        try:
            if create:
                return client.get_or_create_collection(
                    self._config.collection_name,
                    metadata={"hnsw:space": "cosine", "hnsw:search_ef": 200},
                    embedding_function=None,
                )
            return client.get_collection(self._config.collection_name, embedding_function=None)
        except Exception as exc:
            msg = "the knowledge collection is missing or unreadable"
            raise IndexCorruptedError(msg, details={"path": str(self._path)}) from exc

    @property
    def _meta_path(self) -> Path:
        """The sidecar file. The default collection keeps the plain name ``index_meta.json``."""
        name = self._config.collection_name
        if name == DEFAULT_COLLECTION:
            return self._path / META_FILE
        return self._path / f"index_meta.{name}.json"

    def drop(self) -> None:
        """Delete this index (collection and sidecar) without closing the shared store client.

        Used by tests that keep many short-lived indexes in one store directory.
        """
        with contextlib.suppress(Exception):  # dropping a missing collection is fine
            self._chroma().delete_collection(self._config.collection_name)
        self._meta_path.unlink(missing_ok=True)

    def _read_meta(self) -> IndexInfo:
        if not self._path.is_dir() or not self._meta_path.is_file():
            msg = "the knowledge index does not exist; run buildsage-ingest-knowledge first"
            raise IndexCorruptedError(msg, code="index.missing", details={"path": str(self._path)})
        try:
            data = json.loads(self._meta_path.read_text(encoding="utf-8"))
            return IndexInfo(
                embedding_model=str(data["embedding_model"]),
                dimension=int(data["dimension"]),
                index_version=str(data["index_version"]),
                state=str(data["state"]),
                chunk_count=int(data["chunk_count"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            msg = "the knowledge index metadata is unreadable"
            raise IndexCorruptedError(msg, details={"path": str(self._path)}) from None

    def _write_meta(self, info: IndexInfo) -> None:
        self._path.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "embedding_model": info.embedding_model,
                "dimension": info.dimension,
                "index_version": info.index_version,
                "state": info.state,
                "chunk_count": info.chunk_count,
            },
            indent=2,
        )
        temporary = self._meta_path.with_suffix(".tmp")
        try:
            temporary.write_text(payload, encoding="utf-8")
            replace_with_retry(
                temporary,
                self._meta_path,
                attempts=self._config.metadata_replace_attempts,
                delay_s=self._config.metadata_replace_delay_s,
            )
        except OSError as exc:
            msg = "could not write the knowledge index metadata"
            raise IndexBuildError(
                msg, code="index.metadata_write_failed", details={"path": str(self._path)}
            ) from exc

    # ------------------------------------------------------------------------------ reading
    def info(self) -> IndexInfo:
        """Return the index description after checking that the index is usable.

        Raises:
            IndexCorruptedError: The index is missing, unfinished, empty, or inconsistent.
        """
        info = self._read_meta()
        if info.state != "complete":
            msg = "the knowledge index is incomplete (an ingestion did not finish); ingest again"
            raise IndexCorruptedError(msg, code="index.incomplete")
        collection = self._collection(create=False)
        count = int(collection.count())
        if count == 0:
            msg = "the knowledge index is empty"
            raise IndexCorruptedError(msg, code="index.empty")
        if count != info.chunk_count:
            msg = "the knowledge index does not match its metadata"
            raise IndexCorruptedError(
                msg, details={"stored": str(count), "expected": str(info.chunk_count)}
            )
        return info

    def query(
        self, vector: Sequence[float], *, where: dict[str, Any] | None, limit: int
    ) -> list[QueryHit]:
        """Return up to ``limit`` nearest chunks that satisfy ``where``, nearest first.

        Raises:
            IndexCorruptedError: The index is unusable or the query fails.
        """
        collection = self._collection(create=False)
        try:
            count = int(collection.count())
            if count == 0:
                return []
            result = collection.query(
                query_embeddings=[list(vector)],
                n_results=min(limit, count),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            ids = result["ids"][0]
            documents = result["documents"][0]
            metadatas = result["metadatas"][0]
            distances = result["distances"][0]
        except Exception as exc:
            msg = "the knowledge index could not be queried"
            raise IndexCorruptedError(msg) from exc
        return [
            QueryHit(
                chunk_id=str(i),
                text=str(d),
                metadata=dict(m or {}),
                relevance=_clip(1.0 - float(dist)),
            )
            for i, d, m, dist in zip(ids, documents, metadatas, distances, strict=True)
        ]

    def stored_chunks(self) -> list[StoredChunk]:
        """Every stored chunk sorted by ID. For tests and diagnostics."""
        collection = self._collection(create=False)
        data = collection.get(include=["documents", "metadatas"])
        chunks = [
            StoredChunk(str(i), str(d), dict(m or {}))
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
        ]
        return sorted(chunks, key=lambda c: c.chunk_id)

    def doc_ids(self) -> list[str]:
        """The distinct document IDs in the index, sorted."""
        return sorted({str(c.metadata["doc_id"]) for c in self.stored_chunks()})

    # ------------------------------------------------------------------------------ writing
    def _embed(self, records: list[ChunkRecord], embedder: Embedder) -> list[list[float]]:
        if not records:
            return []
        try:
            vectors = embedder.embed_batch(
                [r.embedding_text for r in records], batch_size=self._config.embed_batch_size
            )
        except EmbeddingUnavailableError:
            raise
        except Exception as exc:
            msg = "the embedder failed"
            raise EmbeddingUnavailableError(msg) from exc
        if len(vectors) != len(records) or any(len(v) != len(vectors[0]) for v in vectors):
            msg = "the embedder returned vectors of inconsistent number or length"
            raise EmbeddingUnavailableError(msg)
        return vectors

    def ingest(
        self,
        records_by_doc: Mapping[str, list[ChunkRecord]],
        embedder: Embedder,
        *,
        reset: bool = False,
        prune_missing: bool = False,
    ) -> IngestStats:
        """Store the chunks of the given documents.

        Args:
            records_by_doc: Records per document ID. A document with no records loses its chunks.
            embedder: Computes the vectors. It is called before the store changes.
            reset: Delete the whole index first (needed when the embedding model changes).
            prune_missing: Also delete documents that are not in ``records_by_doc``. Refused when
                ``records_by_doc`` is empty, so a broken source cannot wipe the index.

        Returns:
            What changed.

        Raises:
            EmbeddingUnavailableError: The embedder failed. The store is unchanged.
            IndexBuildError: The embedding model differs from the one the index was built with and
                ``reset`` is false, or writing failed. A failed write leaves the state
                ``building`` so that the index cannot be read until a new ingestion succeeds.
        """
        if prune_missing and not records_by_doc:
            # Every document was rejected (or the source is empty). Pruning would delete the whole
            # index because of a broken source, so refuse instead.
            msg = "no document was accepted, so nothing is pruned; the store was not changed"
            raise IndexBuildError(msg, code="index.prune_without_documents")
        flat = [r for records in records_by_doc.values() for r in records]
        if len({r.chunk_id for r in flat}) != len(flat):
            msg = "two chunks have the same chunk_id; the store was not changed"
            raise IndexBuildError(msg, code="index.duplicate_chunk_id")
        vectors = self._embed(flat, embedder)
        dimension = len(vectors[0]) if vectors else embedder.dimension
        existing = self._existing_meta()
        if reset:
            self._delete_all()
            existing = None
        elif existing is None and self._has_stored_chunks():
            # Without readable metadata the model of the stored vectors cannot be checked, and
            # adding vectors from another model would silently mix two embedding spaces.
            msg = (
                "the index holds chunks but its metadata is missing or unreadable, so its "
                "embedding model cannot be checked; re-ingest with reset"
            )
            raise IndexBuildError(msg, code="index.metadata_unverifiable")
        elif existing is not None and (
            existing.embedding_model != embedder.model_name or existing.dimension != dimension
        ):
            msg = (
                "the index was built with another embedding model; re-ingest with reset "
                f"(index: {existing.embedding_model}, now: {embedder.model_name})"
            )
            raise IndexBuildError(msg, code="index.model_mismatch")

        base = IndexInfo(
            embedding_model=embedder.model_name,
            dimension=dimension,
            index_version=self._config.index_version,
            state="building",
            chunk_count=existing.chunk_count if existing else 0,
        )
        self._write_meta(base)
        try:
            collection = self._collection(create=True)
            removed, gone = self._write(collection, records_by_doc, flat, vectors, prune_missing)
            count = int(collection.count())
        except IndexBuildError:
            raise
        except Exception as exc:
            msg = "writing the knowledge index failed; the index stays marked incomplete"
            raise IndexBuildError(msg) from exc
        self._write_meta(
            IndexInfo(base.embedding_model, base.dimension, base.index_version, "complete", count)
        )
        return IngestStats(len(flat), removed, tuple(gone), count)

    def _existing_meta(self) -> IndexInfo | None:
        if not self._meta_path.is_file():
            return None
        try:
            return self._read_meta()
        except IndexCorruptedError:
            return None

    def _has_stored_chunks(self) -> bool:
        """Whether this collection exists and holds chunks. Never creates anything."""
        if not self._path.is_dir():
            return False
        try:
            collection = self._chroma().get_collection(
                self._config.collection_name, embedding_function=None
            )
            return int(collection.count()) > 0
        except Exception:  # a missing collection is reported by ChromaDB as an exception
            return False

    def _delete_all(self) -> None:
        """Delete this collection and its sidecar only.

        The store directory can hold other collections (and other files), so it is never removed
        as a whole. A store that ChromaDB cannot open at all must be deleted by hand.
        """
        if self._path.is_dir():
            self.drop()

    def _write(
        self,
        collection: Any,
        records_by_doc: Mapping[str, list[ChunkRecord]],
        flat: list[ChunkRecord],
        vectors: list[list[float]],
        prune_missing: bool,
    ) -> tuple[int, list[str]]:
        for start in range(0, len(flat), _WRITE_BATCH):
            part = slice(start, start + _WRITE_BATCH)
            collection.upsert(
                ids=[r.chunk_id for r in flat[part]],
                embeddings=vectors[part],
                documents=[r.text for r in flat[part]],
                metadatas=[dict(r.metadata) for r in flat[part]],
            )
        removed = 0
        for doc_id, records in records_by_doc.items():
            keep = {r.chunk_id for r in records}
            stored = set(collection.get(where={"doc_id": doc_id}, include=[])["ids"])
            stale = sorted(stored - keep)
            if stale:
                collection.delete(ids=stale)
                removed += len(stale)
        gone: list[str] = []
        if prune_missing:
            everything = collection.get(include=["metadatas"])
            by_doc: dict[str, list[str]] = {}
            for chunk_id, meta in zip(everything["ids"], everything["metadatas"], strict=True):
                by_doc.setdefault(str(meta["doc_id"]), []).append(str(chunk_id))
            for doc_id in sorted(set(by_doc) - set(records_by_doc)):
                collection.delete(ids=sorted(by_doc[doc_id]))
                removed += len(by_doc[doc_id])
                gone.append(doc_id)
        return removed, gone
