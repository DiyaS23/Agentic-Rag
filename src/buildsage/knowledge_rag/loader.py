"""Task 12.1: read the knowledge base from a local directory. No network access."""

from __future__ import annotations

from pathlib import Path

from buildsage.common.errors import ConfigurationError
from buildsage.knowledge_rag.models import RawDocument


def load_corpus(root: Path) -> list[RawDocument]:
    """Read every Markdown file in the sub-directories of ``root``.

    Files directly in ``root`` (for example ``FORMAT.md``) are documentation, not corpus
    documents. The result is sorted by relative path, so "the first document seen" is the same on
    every machine. Files are read as UTF-8. A file that is not valid UTF-8 is read with
    replacement characters, so one bad byte cannot stop the whole ingestion. Symbolic links are
    skipped.

    Args:
        root: The knowledge base directory.

    Returns:
        One ``RawDocument`` per file, with its path relative to ``root`` in POSIX form.

    Raises:
        ConfigurationError: ``root`` is not a directory.
    """
    if not root.is_dir():
        msg = f"knowledge base directory not found: {root}"
        raise ConfigurationError(msg, code="config.knowledge_base_missing")
    files = sorted(
        (p for p in root.rglob("*.md") if p.is_file() and not p.is_symlink() and p.parent != root),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    return [
        RawDocument(
            path=p.relative_to(root).as_posix(),
            text=p.read_bytes().decode("utf-8", errors="replace"),
        )
        for p in files
    ]
