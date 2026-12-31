"""Task 9.9: the persistent ChromaDB code index (requirements 6.5 to 6.9, 7.7, 25.5).

Design points (design D-4, D-5, question Q-14):

* **One cosine collection per (repository, commit SHA)**, in the Code RAG's own store directory
  (``Settings.code_index_dir``). Nothing here knows about the Knowledge RAG store. A query names
  its snapshot, so it can only read that snapshot's collection. Every query and lookup also filters
  on ``repository`` and ``commit_sha`` inside the collection, as a second guard (property 10).
* **Collection name**: ``buildsage_code_`` plus the first 48 hex characters of
  ``sha256(repository + NUL + sha)``. That is 63 characters of ``[a-z0-9_]``, inside ChromaDB's
  3 to 512 character limit and character set, however long the repository name is.
* **No silent partial index.** All embeddings are computed *before* the store is touched, so an
  embedding failure changes nothing. A sidecar file ``index_meta.<collection>.json`` records the
  repository, SHA, embedding model, dimension, index version, chunk count, skipped files and a
  state. The state is ``building`` while writing and ``complete`` only at the end (atomic file
  replace). A crash leaves ``building``. Reading such an index is an error, and
  ``CodeIndexer.ensure_index`` rebuilds it.
* **Rebuild writes the whole snapshot.** ``build`` drops the snapshot's collection and writes all
  chunks sorted by chunk ID, so the result of a build depends only on its inputs.
* **Model mismatch.** ``build`` refuses to replace an index made with another embedding model,
  dimension or index version unless ``allow_model_change`` is true (error code
  ``index.model_mismatch``). ``query`` refuses to search an index with another model.
* **Missing, empty or corrupt** indexes raise ``IndexCorruptedError``. They never return empty
  "success" results. There is no concurrency control between processes building the same snapshot.
* Chroma never embeds text itself (``embedding_function=None``) and telemetry is off.

ChromaDB is imported lazily, so importing this module does not import it. ``Any`` is used only for
the ChromaDB objects inside this module.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from buildsage.code_rag.config import COLLECTION_PREFIX, CodeRagConfig
from buildsage.code_rag.metadata import ChunkRecord
from buildsage.common.errors import (
    EmbeddingUnavailableError,
    IndexBuildError,
    IndexCorruptedError,
)
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.retrieval import CodeResultMetadata

_NAME_HEX_CHARS: Final = 48
_EXTRA_KEYS: Final = frozenset({"embedding_model", "index_version"})


def collection_name(repository: str, commit_sha: str) -> str:
    """Deterministic, ChromaDB-valid collection name of one snapshot."""
    digest = hashlib.sha256(f"{repository}\x00{commit_sha}".encode()).hexdigest()
    return COLLECTION_PREFIX + digest[:_NAME_HEX_CHARS]


@dataclass(frozen=True, slots=True)
class CodeIndexInfo:
    """What the sidecar says about one snapshot index.

    ``skipped`` holds ``(path, reason)`` pairs of files left out of the index.
    """

    repository: str
    commit_sha: str
    embedding_model: str
    dimension: int
    index_version: str
    state: str
    chunk_count: int
    skipped: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class CodeHit:
    """One stored chunk. ``relevance`` is ``1 - cosine distance`` clipped to [0, 1] for vector
    hits and ``1.0`` for exact lookups."""

    chunk_id: str
    text: str
    metadata: CodeResultMetadata
    relevance: float


def _clip(value: float) -> float:
    return min(1.0, max(0.0, value))


def _flatten(record: ChunkRecord) -> dict[str, Any]:
    data = record.metadata.model_dump(exclude_none=True, exclude={"kind"})
    data["embedding_model"] = record.embedding_model
    data["index_version"] = record.index_version
    return data


def _to_metadata(raw: Mapping[str, Any] | None) -> CodeResultMetadata:
    try:
        return CodeResultMetadata.model_validate(
            {k: v for k, v in (raw or {}).items() if k not in _EXTRA_KEYS}
        )
    except ValidationError:
        msg = "a stored code chunk has invalid metadata"
        raise IndexCorruptedError(msg) from None


def _scope(repository: str, commit_sha: str, where: Mapping[str, Any] | None) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = [
        {"repository": repository},
        {"commit_sha": commit_sha},
    ]
    if where:
        clauses.append(dict(where))
    return {"$and": clauses}


class CodeIndex:
    """The Code RAG's persistent vector index, one collection per (repository, SHA).

    Args:
        path: The store directory (``Settings.code_index_dir``).
        config: Index version and write batch size.
    """

    def __init__(self, path: Path, config: CodeRagConfig | None = None) -> None:
        self._path = path
        self._config = config or CodeRagConfig()
        self._client: Any = None

    @property
    def path(self) -> Path:
        """The store directory."""
        return self._path

    @property
    def config(self) -> CodeRagConfig:
        """The index parameters."""
        return self._config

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
                msg = "could not open the code store"
                raise IndexCorruptedError(msg, details={"path": str(self._path)}) from exc
        return self._client

    def close(self) -> None:
        """Release the store. Safe to call twice."""
        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if callable(close):
            close()

    def _collection(self, repository: str, commit_sha: str, *, create: bool) -> Any:
        client = self._chroma()
        name = collection_name(repository, commit_sha)
        try:
            if create:
                return client.get_or_create_collection(
                    name,
                    metadata={"hnsw:space": "cosine", "hnsw:search_ef": 200},
                    embedding_function=None,
                )
            return client.get_collection(name, embedding_function=None)
        except Exception as exc:
            msg = "the code collection is missing or unreadable"
            raise IndexCorruptedError(
                msg, code="index.missing", details={"collection": name}
            ) from exc

    def _meta_path(self, repository: str, commit_sha: str) -> Path:
        return self._path / f"index_meta.{collection_name(repository, commit_sha)}.json"

    def _read_meta(self, repository: str, commit_sha: str) -> CodeIndexInfo:
        meta_path = self._meta_path(repository, commit_sha)
        if not meta_path.is_file():
            msg = "no code index exists for this repository and commit"
            raise IndexCorruptedError(msg, code="index.missing", details={"repository": repository})
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            info = CodeIndexInfo(
                repository=str(data["repository"]),
                commit_sha=str(data["commit_sha"]),
                embedding_model=str(data["embedding_model"]),
                dimension=int(data["dimension"]),
                index_version=str(data["index_version"]),
                state=str(data["state"]),
                chunk_count=int(data["chunk_count"]),
                skipped=tuple((str(p), str(r)) for p, r in data["skipped"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            msg = "the code index metadata is unreadable"
            raise IndexCorruptedError(msg, details={"repository": repository}) from None
        if info.repository != repository or info.commit_sha != commit_sha:
            msg = "the code index metadata belongs to another repository or commit"
            raise IndexCorruptedError(msg, details={"repository": repository})
        return info

    def _write_meta(self, info: CodeIndexInfo) -> None:
        self._path.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "repository": info.repository,
                "commit_sha": info.commit_sha,
                "embedding_model": info.embedding_model,
                "dimension": info.dimension,
                "index_version": info.index_version,
                "state": info.state,
                "chunk_count": info.chunk_count,
                "skipped": [list(pair) for pair in info.skipped],
            },
            indent=2,
        )
        meta_path = self._meta_path(info.repository, info.commit_sha)
        temporary = meta_path.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, meta_path)

    def drop(self, repository: str, commit_sha: str) -> None:
        """Delete one snapshot's collection and sidecar. Other snapshots are untouched."""
        if self._path.is_dir():
            with contextlib.suppress(Exception):  # dropping a missing collection is fine
                self._chroma().delete_collection(collection_name(repository, commit_sha))
        self._meta_path(repository, commit_sha).unlink(missing_ok=True)

    # ------------------------------------------------------------------------------ reading
    def peek(self, repository: str, commit_sha: str) -> CodeIndexInfo:
        """Return the sidecar content without checking that the index is usable.

        Raises:
            IndexCorruptedError: ``index.missing`` or an unreadable sidecar.
        """
        return self._read_meta(repository, commit_sha)

    def info(self, repository: str, commit_sha: str) -> CodeIndexInfo:
        """Return the index description after checking that the index is usable.

        Raises:
            IndexCorruptedError: The index is missing (``index.missing``), unfinished
                (``index.incomplete``), empty (``index.empty``) or inconsistent.
        """
        info = self._read_meta(repository, commit_sha)
        if info.state != "complete":
            msg = "the code index is incomplete (a build did not finish); build it again"
            raise IndexCorruptedError(msg, code="index.incomplete")
        collection = self._collection(repository, commit_sha, create=False)
        try:
            count = int(collection.count())
        except Exception as exc:
            msg = "the code collection is unreadable"
            raise IndexCorruptedError(msg) from exc
        if count == 0:
            msg = "the code index is empty"
            raise IndexCorruptedError(msg, code="index.empty")
        if count != info.chunk_count:
            msg = "the code index does not match its metadata"
            raise IndexCorruptedError(
                msg, details={"stored": str(count), "expected": str(info.chunk_count)}
            )
        return info

    def _checked(self, repository: str, commit_sha: str, embedding_model: str | None) -> Any:
        info = self.info(repository, commit_sha)
        if embedding_model is not None and info.embedding_model != embedding_model:
            msg = (
                "the code index was built with another embedding model; build it again "
                f"(index: {info.embedding_model}, now: {embedding_model})"
            )
            raise IndexCorruptedError(msg, code="index.model_mismatch")
        return self._collection(repository, commit_sha, create=False)

    def query(
        self,
        repository: str,
        commit_sha: str,
        vector: Sequence[float],
        *,
        embedding_model: str,
        where: Mapping[str, Any] | None = None,
        limit: int = 10,
    ) -> list[CodeHit]:
        """Return up to ``limit`` nearest chunks of one snapshot, nearest first.

        Args:
            repository: Full name (``owner/name``) of the snapshot.
            commit_sha: Commit of the snapshot.
            vector: Query embedding, made with ``embedding_model``.
            embedding_model: Model of the query vector. Must equal the index model.
            where: Extra ChromaDB metadata filter, for example ``{"is_test": False}``.
            limit: Maximum number of hits.

        Raises:
            IndexCorruptedError: The index is unusable, was built with another model, or the query
                fails.
        """
        collection = self._checked(repository, commit_sha, embedding_model)
        try:
            count = int(collection.count())
            result = collection.query(
                query_embeddings=[list(vector)],
                n_results=max(1, min(limit, count)),
                where=_scope(repository, commit_sha, where),
                include=["documents", "metadatas", "distances"],
            )
            ids = result["ids"][0]
            documents = result["documents"][0]
            metadatas = result["metadatas"][0]
            distances = result["distances"][0]
        except Exception as exc:
            msg = "the code index could not be queried"
            raise IndexCorruptedError(msg) from exc
        return [
            CodeHit(str(i), str(d), _to_metadata(m), _clip(1.0 - float(dist)))
            for i, d, m, dist in zip(ids, documents, metadatas, distances, strict=True)
        ]

    def get(
        self,
        repository: str,
        commit_sha: str,
        *,
        class_name: str | None = None,
        method_name: str | None = None,
        path: str | None = None,
        limit: int = 10,
    ) -> list[CodeHit]:
        """Exact metadata lookup in one snapshot, sorted by path, start line and chunk ID.

        At least one of ``class_name``, ``method_name`` and ``path`` is required. Returns an empty
        list when nothing matches (the index itself is valid).

        Raises:
            ValueError: No key was given.
            IndexCorruptedError: The index is unusable.
        """
        keys = {
            k: v
            for k, v in (("class_name", class_name), ("method_name", method_name), ("path", path))
            if v
        }
        if not keys:
            raise ValueError("set at least one of class_name, method_name, path")
        collection = self._checked(repository, commit_sha, None)
        where = _scope(repository, commit_sha, None)
        where["$and"].extend({k: v} for k, v in keys.items())
        try:
            data = collection.get(where=where, include=["documents", "metadatas"])
            rows = list(zip(data["ids"], data["documents"], data["metadatas"], strict=True))
        except Exception as exc:
            msg = "the code index could not be read"
            raise IndexCorruptedError(msg) from exc
        hits = [CodeHit(str(i), str(d), _to_metadata(m), 1.0) for i, d, m in rows]
        hits.sort(key=lambda h: (h.metadata.path, h.metadata.start_line, h.chunk_id))
        return hits[:limit]

    def stored_chunks(self, repository: str, commit_sha: str) -> list[CodeHit]:
        """Every stored chunk of one snapshot sorted by chunk ID. For tests and diagnostics."""
        collection = self._collection(repository, commit_sha, create=False)
        data = collection.get(include=["documents", "metadatas"])
        hits = [
            CodeHit(str(i), str(d), _to_metadata(m), 1.0)
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
        ]
        return sorted(hits, key=lambda h: h.chunk_id)

    # ------------------------------------------------------------------------------ writing
    def _embed(self, records: Sequence[ChunkRecord], embedder: Embedder) -> list[list[float]]:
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

    def build(
        self,
        repository: str,
        commit_sha: str,
        records: Sequence[ChunkRecord],
        embedder: Embedder,
        *,
        skipped: Sequence[tuple[str, str]] = (),
        allow_model_change: bool = False,
    ) -> CodeIndexInfo:
        """Write the index of one snapshot, replacing any earlier index of the same snapshot.

        Args:
            repository: Full name of the repository.
            commit_sha: Commit of the snapshot.
            records: The chunks. Every record must belong to this repository and commit.
            embedder: Computes the vectors. It is called before the store changes.
            skipped: ``(path, reason)`` pairs of files left out, kept in the sidecar.
            allow_model_change: Replace an existing index that was made with another embedding
                model, dimension or index version. Without it that is an error.

        Returns:
            The description of the complete index.

        Raises:
            EmbeddingUnavailableError: The embedder failed. The store is unchanged.
            IndexBuildError: ``index.empty_source`` (no records), ``index.duplicate_chunk_id``,
                ``index.foreign_chunk`` (a record of another snapshot), ``index.model_mismatch``,
                or a failed write. A failed write leaves the state ``building``.
        """
        if not records:
            msg = "the snapshot has no indexable chunks, so no index was built"
            raise IndexBuildError(msg, code="index.empty_source")
        ordered = sorted(records, key=lambda r: r.chunk_id)
        if len({r.chunk_id for r in ordered}) != len(ordered):
            msg = "two chunks have the same chunk_id; the store was not changed"
            raise IndexBuildError(msg, code="index.duplicate_chunk_id")
        if any(
            r.metadata.repository != repository or r.metadata.commit_sha != commit_sha
            for r in ordered
        ):
            msg = "a chunk belongs to another repository or commit; the store was not changed"
            raise IndexBuildError(msg, code="index.foreign_chunk")
        vectors = self._embed(ordered, embedder)
        dimension = len(vectors[0])

        try:
            existing: CodeIndexInfo | None = self._read_meta(repository, commit_sha)
        except IndexCorruptedError:
            existing = None
        if (
            existing is not None
            and not allow_model_change
            and (
                existing.embedding_model != embedder.model_name
                or existing.dimension != dimension
                or existing.index_version != self._config.index_version
            )
        ):
            msg = (
                "the code index was built with another embedding model or index version; "
                f"re-index (index: {existing.embedding_model}, now: {embedder.model_name})"
            )
            raise IndexBuildError(msg, code="index.model_mismatch")

        base = CodeIndexInfo(
            repository=repository,
            commit_sha=commit_sha,
            embedding_model=embedder.model_name,
            dimension=dimension,
            index_version=self._config.index_version,
            state="building",
            chunk_count=0,
            skipped=tuple(sorted(skipped)),
        )
        self._write_meta(base)  # building: the index cannot be read until the end
        try:
            with contextlib.suppress(Exception):
                self._chroma().delete_collection(collection_name(repository, commit_sha))
            collection = self._collection(repository, commit_sha, create=True)
            self._upsert_batches(collection, ordered, vectors)
            count = int(collection.count())
            if count != len(ordered):
                msg = "the stored chunk count differs from the number of chunks written"
                raise IndexBuildError(msg, code="index.count_mismatch")
        except IndexBuildError:
            raise
        except Exception as exc:
            msg = "writing the code index failed; the index stays marked incomplete"
            raise IndexBuildError(msg) from exc
        done = CodeIndexInfo(
            base.repository,
            base.commit_sha,
            base.embedding_model,
            base.dimension,
            base.index_version,
            "complete",
            count,
            base.skipped,
        )
        self._write_meta(done)
        return done

    def _upsert_batches(
        self, collection: Any, records: Sequence[ChunkRecord], vectors: list[list[float]]
    ) -> None:
        step = self._config.write_batch_size
        for start in range(0, len(records), step):
            part = slice(start, start + step)
            collection.upsert(
                ids=[r.chunk_id for r in records[part]],
                embeddings=vectors[part],
                documents=[r.text for r in records[part]],
                metadatas=[_flatten(r) for r in records[part]],
            )
