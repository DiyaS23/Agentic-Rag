"""Read-only source provider over a local directory.

``read_file`` enforces two rules itself, so callers that bypass ``FileFilter`` cannot read
secrets: secret file names (default ``.env`` and ``.env.*``, except ``.env.example``) and any
path with a component in the skip-dir set (``.git`` and others) are refused. ``list_files`` is
unchanged and still lists secret files, so the filter can report them as ``secret_file``.

Race note: the final file is opened with ``O_NOFOLLOW`` and ``O_NONBLOCK`` and checked through
``fstat`` on the descriptor, so a swap of the last component for a symlink or FIFO is caught.
An intermediate directory swapped for a symlink between the component checks and the open is
mitigated by those checks and the root check, but not eliminated. That needs ``openat``-style
traversal (``dir_fd``), which is not done here.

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

from buildsage.code_rag.secrets import (
    DEFAULT_SECRET_EXCEPTIONS,
    DEFAULT_SECRET_GLOBS,
    is_secret_name,
)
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
        secret_globs: Collection[str] = DEFAULT_SECRET_GLOBS,
        secret_exceptions: Collection[str] = DEFAULT_SECRET_EXCEPTIONS,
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
        self._secret_globs = tuple(secret_globs)
        self._secret_exceptions = tuple(secret_exceptions)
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
            SourceProviderError: The path is unsafe, secret, in a skipped directory, a symlink,
                missing, not a regular file or over the size limit.
        """
        _validate_relative(path)
        if is_secret_name(path, self._secret_globs, self._secret_exceptions):
            raise SourceProviderError(
                f"Refusing to read a secret file: {path}", code="source.secret"
            )
        if any(part in self._skip_dirs for part in path.split("/")[:-1]) or (
            path.split("/")[-1] in self._skip_dirs
        ):
            raise SourceProviderError(
                f"Refusing to read from a skipped directory: {path}", code="source.skipped_dir"
            )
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
        return self._read_checked(resolved, path)

    def _read_checked(self, resolved: Path, path: str) -> bytes:
        """Open without following a final symlink, check the descriptor, read within the limit."""
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(resolved, flags)
        except FileNotFoundError as exc:
            raise SourceProviderError(f"File not found: {path}", code="source.not_found") from exc
        except OSError as exc:
            # ELOOP from O_NOFOLLOW lands here, as does any permission error.
            raise SourceProviderError(f"Cannot read file: {path}", code="source.symlink") from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise SourceProviderError(f"Not a regular file: {path}", code="source.not_found")
            if info.st_size > self._max_file_bytes:
                raise SourceProviderError(
                    f"File is over the size limit: {path}", code="source.too_large"
                )
            chunks: list[bytes] = []
            remaining = self._max_file_bytes + 1
            while remaining > 0:
                chunk = os.read(fd, min(remaining, 1 << 20))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
        except OSError as exc:
            raise SourceProviderError(f"Cannot read file: {path}") from exc
        finally:
            os.close(fd)
        data = b"".join(chunks)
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
