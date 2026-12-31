"""Real Code RAG index over ``datasets/dev_a`` for the evaluation harness (FR-21, task 10.4).

For each scenario ID of the query file (and ``None`` for the base app) this module copies
``datasets/dev_a/java_app`` to a working folder, applies the scenario ``patch.diff``, indexes the
result with ``CodeIndexer`` and returns the real ``CodeRetriever`` over it. Each variant is its own
snapshot: the commit SHA is derived from the SHA-256 of the source tree, so a different tree never
shares an index.

Offline: nothing here uses the network. A real embedding model is only loaded when requested.
This module never imports ``buildsage.knowledge_rag``.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from buildsage.code_rag.chunking import ChunkerConfig, default_registry
from buildsage.code_rag.index import CodeIndex
from buildsage.code_rag.indexer import CodeIndexer
from buildsage.code_rag.retriever import CodeRetriever
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.code_rag.sources.local import DEFAULT_SKIP_DIRS
from buildsage.common.embedding import SentenceTransformerEmbedder
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.retrieval import CodeFilters, RetrievalQuery, RetrievalResponse, Retriever
from buildsage.contracts.testing.fake_embedder import FakeEmbedder

DATASET_ROOT: Final = Path(__file__).resolve().parents[2] / "datasets" / "dev_a"
EVAL_REPOSITORY: Final = "buildsage/dev-a-eval"
EMBEDDER_KINDS: Final = ("fake", "real")

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _strip(path: str) -> str:
    return path.split("\t")[0].removeprefix("a/").removeprefix("b/")


def apply_unified_diff(root: Path, diff: str) -> None:
    """Apply a ``-p1`` unified diff under ``root``. Raises ``ValueError`` on any mismatch."""
    lines = diff.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].startswith("--- "):
            i += 1
            continue
        target = root / _strip(lines[i + 1].removeprefix("+++ "))
        i += 2
        old = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
        out: list[str] = []
        pos = 0
        while i < len(lines) and (m := _HUNK.match(lines[i])):
            old_len = int(m.group(2) or 1)
            new_len = int(m.group(4) or 1)
            start = int(m.group(1)) + (0 if old_len else 1)
            out.extend(old[pos : start - 1])
            pos = start - 1
            i += 1
            while old_len > 0 or new_len > 0:
                tag, text = lines[i][:1], lines[i][1:]
                i += 1
                if tag in {" ", "-"}:
                    if pos >= len(old) or old[pos] != text:
                        msg = f"hunk does not match {target.name} at line {pos + 1}"
                        raise ValueError(msg)
                    pos += 1
                    old_len -= 1
                if tag in {" ", "+"}:
                    out.append(text)
                    new_len -= 1
            while i < len(lines) and lines[i].startswith("\\"):
                i += 1
        out.extend(old[pos:])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(out) + "\n", encoding="utf-8")


def tree_sha256(root: str | Path) -> str:
    """Deterministic SHA-256 over a source tree: sorted relative paths and file contents.

    Folders in ``DEFAULT_SKIP_DIRS`` are ignored, as they are for indexing.
    """
    base = Path(root)
    digest = hashlib.sha256()
    for path in sorted(p for p in base.rglob("*") if p.is_file()):
        rel = path.relative_to(base)
        if any(part in DEFAULT_SKIP_DIRS for part in rel.parts):
            continue
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{rel.as_posix()}\0{content}\n".encode())
    return digest.hexdigest()


def build_embedder(kind: str, model: str | None, *, batch_size: int = 16) -> Embedder:
    """Create the embedder: ``fake`` (offline, deterministic) or ``real`` (Sentence Transformers).

    For ``real`` the model is loaded immediately, so a missing extra or model fails here with
    ``EmbeddingUnavailableError`` and not in the middle of a run.

    Raises:
        ValueError: Unknown ``kind``, or ``real`` without ``model``.
        EmbeddingUnavailableError: The real model cannot be loaded.
    """
    if kind == "fake":
        return FakeEmbedder()
    if kind != "real":
        msg = f"unknown embedder {kind!r}, expected one of {EMBEDDER_KINDS}"
        raise ValueError(msg)
    if not model or not model.strip():
        msg = "the real embedder needs a model name (--model)"
        raise ValueError(msg)
    embedder = SentenceTransformerEmbedder(model, batch_size=batch_size)
    _ = embedder.dimension  # loads the model now
    return embedder


class ScopedRetriever:
    """Adds the repository and commit scope of one snapshot to every query's filters."""

    def __init__(self, inner: Retriever, repository: str, commit_sha: str) -> None:
        self._inner = inner
        self._repository = repository
        self._commit_sha = commit_sha

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        """Run ``query`` against the snapshot."""
        base = query.filters if isinstance(query.filters, CodeFilters) else CodeFilters()
        scoped = base.model_copy(
            update={"repository": self._repository, "commit_sha": self._commit_sha}
        )
        return self._inner.retrieve(query.model_copy(update={"filters": scoped}))


@dataclass
class DatasetIndexes:
    """Indexes of the base app and its scenario variants, built once per run."""

    embedder: Embedder
    index: CodeIndex
    chunker: ChunkerConfig
    snapshots: dict[str | None, str] = field(default_factory=dict)
    """``scenario_id`` -> commit SHA of the snapshot."""
    tree_hashes: dict[str | None, str] = field(default_factory=dict)
    """``scenario_id`` -> SHA-256 of the indexed source tree."""

    def retriever_factory(
        self, *, tau_rel: float | None, tau_conf: float | None
    ) -> Callable[[str | None], Retriever]:
        """Factory for ``run_evaluation``. Indexes are reused, so thresholds can be swept."""

        def factory(scenario_id: str | None) -> Retriever:
            sha = self.snapshots[scenario_id]
            real = CodeRetriever(self.index, self.embedder, tau_rel=tau_rel, tau_conf=tau_conf)
            return ScopedRetriever(real, EVAL_REPOSITORY, sha)

        return factory

    @property
    def index_version(self) -> str:
        """Index layout version in use."""
        return self.index.config.index_version

    def tree_hash_summary(self) -> dict[str, str]:
        """Per-variant tree hashes (key ``base`` for the base app)."""
        return {(sid or "base"): h for sid, h in sorted(self.tree_hashes.items(), key=_sort_key)}

    def combined_tree_hash(self) -> str:
        """One SHA-256 over all variant hashes."""
        digest = hashlib.sha256()
        for key, value in self.tree_hash_summary().items():
            digest.update(f"{key}\0{value}\n".encode())
        return digest.hexdigest()


def _sort_key(item: tuple[str | None, str]) -> str:
    return item[0] or ""


def build_dataset_indexes(
    scenario_ids: Iterable[str | None],
    *,
    embedder: Embedder,
    index_dir: Path,
    work_dir: Path,
    chunker: ChunkerConfig | None = None,
    dataset_root: Path = DATASET_ROOT,
) -> DatasetIndexes:
    """Build (or reuse) one index per scenario variant. Always includes the base app.

    Args:
        scenario_ids: Scenario IDs used by the queries (``None`` is the base app).
        embedder: The code embedder.
        index_dir: Folder of the ChromaDB index.
        work_dir: Scratch folder for patched copies of the app.
        chunker: Chunk size limits (defaults of ``ChunkerConfig``).
        dataset_root: ``datasets/dev_a`` folder.

    Raises:
        ValueError: A scenario folder or patch is invalid.
        BuildSageError: Indexing failed (for example ``EmbeddingUnavailableError``).
    """
    config = chunker or ChunkerConfig()
    indexer = CodeIndexer(CodeIndex(index_dir), embedder, registry=default_registry(config))
    result = DatasetIndexes(embedder=embedder, index=indexer.index, chunker=config)
    repository = RepositoryRef.parse(EVAL_REPOSITORY)
    for sid in sorted({*scenario_ids, None}, key=lambda s: s or ""):
        root = work_dir / (sid or "base")
        shutil.copytree(dataset_root / "java_app", root)
        if sid is not None:
            patch = dataset_root / "scenarios" / sid / "patch.diff"
            try:
                diff = patch.read_text(encoding="utf-8")
            except OSError:
                msg = f"unknown scenario {sid!r}: no patch.diff"
                raise ValueError(msg) from None
            apply_unified_diff(root, diff)
        digest = tree_sha256(root)
        sha = digest[:40]
        indexer.ensure_index(LocalDirectorySource(repository, sha, root))
        result.snapshots[sid] = sha
        result.tree_hashes[sid] = digest
    return result


def chunking_config(chunker: ChunkerConfig) -> Mapping[str, int]:
    """The chunk size limits as recorded in reports."""
    return {
        "max_chunk_lines": chunker.max_chunk_lines,
        "max_chunk_chars": chunker.max_chunk_chars,
        "window_overlap_lines": chunker.window_overlap_lines,
    }
