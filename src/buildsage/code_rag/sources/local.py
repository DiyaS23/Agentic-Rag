"""Read-only source provider over a local directory.

The provider never executes, imports or compiles files and never applies patches. To serve a
scenario variant, build it over the root of a patched copy, for example::

    shutil.copytree(app_root, tmp_path / "variant")
    (tmp_path / "variant" / "path" / "File.java").write_text(patched_text)
    LocalDirectorySource(repository, sha, tmp_path / "variant")
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Collection
from pathlib import Path

from buildsage.common.errors import SourceProviderError
from buildsage.common.settings import load_settings
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import SourceFileInfo

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        ".gradle",
        ".idea",
        "target",
        "build",
        "node_modules",
    }
)

_COMMIT_SHA = re.compile(r"^[0-9a-f]{7,64}$")
_MAX_PATH_LENGTH = 1024


class LocalDirectorySource:
    """A ``SourceProvider`` backed by a local directory root."""

    def __init__(
        self,
        repository: RepositoryRef,
        commit_sha: str,
        root: str | Path,
        *,
        skip_dirs: Collection[str] = DEFAULT_SKIP_DIRS,
        max_file_bytes: int | None = None,
    ) -> None:
        """Create the provider.

        Raises:
            SourceProviderError: The commit SHA is invalid, the root is not an existing
                directory, or ``max_file_bytes`` is not positive.
        """
        if not _COMMIT_SHA.fullmatch(commit_sha):
            raise SourceProviderError("Invalid commit SHA.", code="source.invalid_commit")
        try:
            resolved = Path(root).resolve()
            is_dir = resolved.is_dir()
        except (OSError, ValueError):
            is_dir = False
        if not is_dir:
            raise SourceProviderError(
                "Source root does not exist or is not a directory.", code="source.bad_root"
            )
        limit = max_file_bytes if max_file_bytes is not None else _default_limit()
        if limit < 1:
            raise SourceProviderError("max_file_bytes must be positive.", code="source.bad_limit")
        self._repository = repository
        self._commit_sha = commit_sha
        self._root = resolved
        self._skip_dirs = frozenset(skip_dirs)
        self._max_file_bytes = limit

    @property
    def repository(self) -> RepositoryRef:
        """The repository the snapshot belongs to."""
        return self._repository

    @property
    def commit_sha(self) -> str:
        """The commit label of the snapshot."""
        return self._commit_sha

    def list_files(self) -> tuple[SourceFileInfo, ...]:
        """List regular files under the root, sorted by relative POSIX path.

        Symlinks (files and directories) and skipped directories are not listed or followed.

        Raises:
            SourceProviderError: The directory tree cannot be read.
        """
        entries: list[SourceFileInfo] = []
        failures: list[OSError] = []
        for current, dirnames, filenames in os.walk(
            self._root, followlinks=False, onerror=failures.append
        ):
            base = Path(current)
            dirnames[:] = [
                name
                for name in dirnames
                if name not in self._skip_dirs and not (base / name).is_symlink()
            ]
            for name in filenames:
                full = base / name
                try:
                    info = full.lstat()
                except OSError as exc:
                    raise SourceProviderError("Cannot read the source tree.") from exc
                if not stat.S_ISREG(info.st_mode):
                    continue
                relative = full.relative_to(self._root).as_posix()
                if len(relative) > _MAX_PATH_LENGTH:
                    continue
                entries.append(SourceFileInfo(path=relative, size_bytes=info.st_size))
        if failures:
            raise SourceProviderError("Cannot read the source tree.") from failures[0]
        return tuple(sorted(entries, key=lambda entry: entry.path))

    def read_file(self, path: str) -> bytes:
        """Return the unmodified bytes of one regular file inside the root.

        Raises:
            SourceProviderError: The path is unsafe, a symlink, missing or over the size limit.
        """
        _validate_relative(path)
        candidate = self._root
        for part in path.split("/"):
            candidate = candidate / part
            if candidate.is_symlink():
                raise SourceProviderError(
                    f"Refusing to read a symlink: {path}", code="source.symlink"
                )
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise SourceProviderError(f"Cannot resolve path: {path}") from exc
        if not resolved.is_relative_to(self._root):
            raise SourceProviderError(f"Path escapes the source root: {path}", code="source.unsafe")
        try:
            info = resolved.lstat()
        except FileNotFoundError as exc:
            raise SourceProviderError(f"File not found: {path}", code="source.not_found") from exc
        except OSError as exc:
            raise SourceProviderError(f"Cannot read file: {path}") from exc
        if not stat.S_ISREG(info.st_mode):
            raise SourceProviderError(f"Not a regular file: {path}", code="source.not_found")
        if info.st_size > self._max_file_bytes:
            raise SourceProviderError(
                f"File is over the size limit: {path}", code="source.too_large"
            )
        try:
            with open(resolved, "rb") as handle:
                data = handle.read(self._max_file_bytes + 1)
        except OSError as exc:
            raise SourceProviderError(f"Cannot read file: {path}") from exc
        if len(data) > self._max_file_bytes:
            raise SourceProviderError(
                f"File is over the size limit: {path}", code="source.too_large"
            )
        return data


def _validate_relative(path: str) -> None:
    """Reject empty, absolute, backslash, NUL and ``..`` paths."""
    if not path or not path.strip():
        raise SourceProviderError("Empty path.", code="source.unsafe")
    if "\x00" in path or "\\" in path:
        raise SourceProviderError("Unsafe path characters.", code="source.unsafe")
    if len(path) > _MAX_PATH_LENGTH:
        raise SourceProviderError("Path is too long.", code="source.unsafe")
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise SourceProviderError("Absolute paths are not allowed.", code="source.unsafe")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SourceProviderError(f"Unsafe path segments: {path}", code="source.unsafe")


def _default_limit() -> int:
    return load_settings(env_file=None).max_file_bytes
