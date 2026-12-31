"""Task 9.9: build the code index of one source snapshot on demand (Q-14).

``CodeIndexer.ensure_index(source)`` implements the ``CodeIndexer`` protocol. The index is cached
per (repository, commit SHA): a complete index with the same embedding model and index version is
returned without reading the source (``built=False``). Anything else is (re)built:

* no index, a ``building`` index (crashed or failed build), or a missing or corrupt sidecar or
  collection: rebuilt;
* a complete index made with another embedding model or index version: with
  ``on_model_mismatch="rebuild"`` (default) that snapshot's collection is replaced, because the
  index is derived data and a commit is immutable. With ``"raise"`` an ``IndexBuildError`` with code
  ``index.model_mismatch`` reports the re-index requirement.

Build steps: filter (``FileFilter``), chunk (chunker registry), build records, embed and write
(``CodeIndex.build``). Skipped files are kept in the index sidecar and reported on every call as
``"<path>: <reason>"`` in ``IndexBuildResult.skipped_files`` (the contract has no separate reason
field).
"""

from __future__ import annotations

from typing import Literal

from buildsage.code_rag.chunking import ChunkerRegistry, CodeChunk, chunk_file
from buildsage.code_rag.filtering import FileFilter
from buildsage.code_rag.index import CodeIndex, CodeIndexInfo
from buildsage.code_rag.metadata import ChunkMetadataError, build_chunk_records
from buildsage.common.errors import IndexBuildError, IndexCorruptedError
from buildsage.contracts.protocols import Embedder, IndexBuildResult, SourceProvider

MismatchPolicy = Literal["rebuild", "raise"]


class CodeIndexer:
    """Builds or finds the code index of a snapshot.

    Args:
        index: The persistent index.
        embedder: The code embedder.
        file_filter: File filter (default: the recommended scope).
        registry: Chunker registry (default: ``default_registry()``).
        on_model_mismatch: ``"rebuild"`` or ``"raise"`` (see the module docstring).
    """

    def __init__(
        self,
        index: CodeIndex,
        embedder: Embedder,
        *,
        file_filter: FileFilter | None = None,
        registry: ChunkerRegistry | None = None,
        on_model_mismatch: MismatchPolicy = "rebuild",
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._filter = file_filter or FileFilter()
        self._registry = registry
        self._policy = on_model_mismatch

    @property
    def index(self) -> CodeIndex:
        """The index this indexer writes to."""
        return self._index

    def ensure_index(self, source: SourceProvider) -> IndexBuildResult:
        """Make sure a complete index of ``source`` exists and describe it.

        Raises:
            SourceProviderError: The snapshot cannot be listed.
            EmbeddingUnavailableError: The embedder failed. Nothing is marked complete.
            IndexBuildError: No indexable chunk, invalid chunk metadata, a failed write, or a model
                mismatch with ``on_model_mismatch="raise"``.
        """
        repository = source.repository
        sha = source.commit_sha
        full_name = repository.full_name
        try:
            info = self._index.info(full_name, sha)
        except IndexCorruptedError:
            info = None  # missing, building or corrupt: rebuild below
        if info is not None:
            if self._matches(info):
                return self._result(source, info, built=False)
            if self._policy == "raise":
                msg = (
                    "the code index was built with another embedding model or index version; "
                    f"re-index (index: {info.embedding_model}, now: {self._embedder.model_name})"
                )
                raise IndexBuildError(msg, code="index.model_mismatch")

        result = self._filter.filter(source)
        chunks: list[CodeChunk] = []
        for file in result.included:
            chunks.extend(chunk_file(file, self._registry))
        try:
            records = build_chunk_records(
                chunks,
                repository=repository,
                commit_sha=sha,
                embedding_model=self._embedder.model_name,
                index_version=self._index.config.index_version,
            )
        except ChunkMetadataError as exc:
            raise IndexBuildError(str(exc), code="index.invalid_chunk") from None
        built = self._index.build(
            full_name,
            sha,
            records,
            self._embedder,
            skipped=[(s.path, s.reason) for s in result.skipped],
            allow_model_change=True,
        )
        return self._result(source, built, built=True)

    def _matches(self, info: CodeIndexInfo) -> bool:
        return (
            info.embedding_model == self._embedder.model_name
            and info.index_version == self._index.config.index_version
        )

    @staticmethod
    def _result(source: SourceProvider, info: CodeIndexInfo, *, built: bool) -> IndexBuildResult:
        return IndexBuildResult(
            repository=source.repository,
            commit_sha=source.commit_sha,
            index_version=info.index_version,
            embedding_model=info.embedding_model,
            chunk_count=info.chunk_count,
            built=built,
            skipped_files=tuple(f"{path}: {reason}" for path, reason in info.skipped),
        )
