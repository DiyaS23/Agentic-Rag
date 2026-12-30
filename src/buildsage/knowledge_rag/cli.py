"""Task 12.9: ``buildsage-ingest-knowledge``, a manual and idempotent ingestion command.

It reads the knowledge base from disk, validates and chunks it, embeds it with the configured
local model, and writes the Knowledge RAG index. It prints the ingestion report. Run it again after
editing the documents: unchanged documents are updated in place and removed chunks are deleted.

Exit codes: 0 done (rejected documents are reported, they do not fail the run), 2 invalid
configuration or source, 3 the embedding model or the index failed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from buildsage.common.errors import (
    BuildSageError,
    ConfigurationError,
    EmbeddingUnavailableError,
    IndexBuildError,
    IndexCorruptedError,
)
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.protocols import Embedder
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.ingest import ingest_directory

EmbedderFactory = Callable[[Settings], Embedder]


def _default_embedder(settings: Settings) -> Embedder:
    from buildsage.knowledge_rag.embedding import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(
        settings.knowledge_embedding_model, batch_size=settings.embed_batch_size
    )


def build_parser() -> argparse.ArgumentParser:
    """The command line parser."""
    parser = argparse.ArgumentParser(
        prog="buildsage-ingest-knowledge",
        description="Ingest the knowledge base into the local Knowledge RAG index.",
    )
    parser.add_argument(
        "--source", type=Path, default=Path("knowledge_base"), help="knowledge base directory"
    )
    parser.add_argument(
        "--store", type=Path, default=None, help="index directory (default: KNOWLEDGE_INDEX_DIR)"
    )
    parser.add_argument(
        "--reset", action="store_true", help="delete the index first (needed after a model change)"
    )
    parser.add_argument(
        "--prune", action="store_true", help="also remove documents that are no longer in --source"
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder_factory: EmbedderFactory | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the command. The keyword arguments let tests inject settings and a fake embedder."""
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    args = build_parser().parse_args(argv)
    index: KnowledgeIndex | None = None
    try:
        active = settings or load_settings()
        store = args.store or active.knowledge_index_dir
        embedder = (embedder_factory or _default_embedder)(active)
        index = KnowledgeIndex(store, KnowledgeRagConfig.from_settings(active))
        report = ingest_directory(
            args.source,
            index,
            embedder,
            KnowledgeRagConfig.from_settings(active),
            reset=args.reset,
            prune_missing=args.prune,
        )
    except ConfigurationError as exc:
        err.write(f"configuration error: {exc}\n")
        return 2
    except (EmbeddingUnavailableError, IndexBuildError, IndexCorruptedError) as exc:
        err.write(f"ingestion failed: {exc}\n")
        return 3
    except BuildSageError as exc:
        err.write(f"error: {exc}\n")
        return 3
    finally:
        if index is not None:
            index.close()
    out.write((report.model_dump_json(indent=2) if args.json else report.summary()) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
