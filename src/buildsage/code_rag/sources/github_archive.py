"""Read-only source provider that fetches a repository snapshot as a GitHub tarball (OD-19).

``GitHubArchiveSourceProvider.fetch`` downloads ``GET /repos/{owner}/{repo}/tarball/{sha}``
through ``GitHubClient`` (bounded by ``max_archive_bytes``), extracts it with the standard library
``tarfile`` into the source cache, and returns a ``LocalDirectorySource`` over the extracted
tree, so the indexer reads GitHub and local snapshots through the same interface and the same
secret-file and symlink protections.

Nothing is cloned, no git runs, no hook or archive content is executed, imported or compiled.

Extraction rules, applied to every member:

* Paths with ``..`` or empty or ``.`` segments, absolute paths, backslashes, NUL bytes, drive
  letters, or more than 1024 characters are rejected (the whole archive fails).
* Devices, FIFOs, sparse files and unknown member types are rejected.
* Symlinks and hardlinks are skipped: never created, never followed.
* Regular files over ``max_file_bytes`` are skipped (not written). The sum of all declared file
  sizes must stay within ``max_archive_total_bytes`` and the number of members within
  ``max_archive_files``, otherwise the archive is rejected.
* The single top-level directory GitHub adds (``owner-repo-shortsha/``) is stripped. More than
  one top-level name, or a file at the top level, is rejected.
* The snapshot identity is checked: the pax comment (the commit SHA GitHub writes) or, when it is
  missing, the ``-<first 7 SHA characters>`` suffix of the top-level directory must match.
* Extraction happens in a temporary directory beside the final cache directory and is renamed
  into place only on success. Any failure removes the temporary directory.

Error messages never contain file contents or tokens. They may name an archive member path.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Final

from buildsage.code_rag.sources.local import LocalDirectorySource
from buildsage.common.errors import SourceProviderError
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import GitHubClient

logger = logging.getLogger(__name__)

_FULL_SHA: Final = re.compile(r"^[0-9a-f]{40}$")
_DRIVE: Final = re.compile(r"^[A-Za-z]:")
_MAX_PATH_LENGTH: Final = 1024
_CHUNK: Final = 1 << 16
_FILE_MODE: Final = 0o644


class GitHubArchiveSourceProvider:
    """Fetches and caches read-only repository snapshots from GitHub tarballs.

    Args:
        client: The GitHub client (its ``download_repository_archive`` is the only call used).
        cache_dir: Root of the source cache. Defaults to ``Settings.source_cache_dir``.
        max_archive_bytes: Download limit. Defaults to ``Settings.max_archive_bytes``.
        max_total_bytes: Total declared file size limit. Defaults to
            ``Settings.max_archive_total_bytes``.
        max_files: Member count limit. Defaults to ``Settings.max_archive_files``.
        max_file_bytes: Per-file limit. Defaults to ``Settings.max_file_bytes``.
        settings: Settings used for the defaults above.
    """

    def __init__(
        self,
        client: GitHubClient,
        *,
        cache_dir: str | Path | None = None,
        max_archive_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_files: int | None = None,
        max_file_bytes: int | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or load_settings(env_file=None)
        self._client = client
        self._cache = Path(cache_dir if cache_dir is not None else cfg.source_cache_dir)
        self._max_archive = (
            max_archive_bytes if max_archive_bytes is not None else (cfg.max_archive_bytes)
        )
        self._max_total = (
            max_total_bytes if max_total_bytes is not None else (cfg.max_archive_total_bytes)
        )
        self._max_files = max_files if max_files is not None else cfg.max_archive_files
        self._max_file = max_file_bytes if max_file_bytes is not None else cfg.max_file_bytes
        if min(self._max_archive, self._max_total, self._max_files, self._max_file) < 1:
            raise SourceProviderError("Archive limits must be positive.", code="source.bad_limit")

    def fetch(self, repository: RepositoryRef, commit_sha: str) -> LocalDirectorySource:
        """Return the snapshot of ``repository`` at ``commit_sha``, downloading it if needed.

        A snapshot already in the cache is reused without a request.

        Raises:
            SourceProviderError: The SHA is not a full lowercase 40-hex commit SHA, the repository
                does not match its own validated name, or the archive is unsafe, too large, empty,
                corrupt or for another commit.
            BuildSageError: GitHub errors from the client (not found, rate limit, timeout...).
        """
        if not _FULL_SHA.fullmatch(commit_sha):
            raise SourceProviderError(
                "A full 40-character commit SHA is required.", code="source.invalid_commit"
            )
        if repository.full_name != f"{repository.owner}/{repository.name}" or repository.name in {
            ".",
            "..",
        }:
            raise SourceProviderError("Invalid repository.", code="source.invalid_repository")
        final = self._snapshot_dir(repository, commit_sha)
        if final.is_dir():
            return LocalDirectorySource(repository, commit_sha, final)
        data = self._client.download_repository_archive(
            repository, commit_sha, max_bytes=self._max_archive
        )
        if len(data) > self._max_archive:
            raise SourceProviderError(
                "The repository archive is over the download size limit.",
                code="source.archive_too_large",
            )
        self._install(data, final, commit_sha)
        return LocalDirectorySource(repository, commit_sha, final)

    # ------------------------------------------------------------------ internals
    def _snapshot_dir(self, repository: RepositoryRef, commit_sha: str) -> Path:
        # Owner and name are validated by ``RepositoryRef``. Lowercase them: GitHub treats them
        # case-insensitively and some filesystems do too.
        return self._cache / repository.owner.lower() / repository.name.lower() / commit_sha

    def _install(self, data: bytes, final: Path, commit_sha: str) -> None:
        try:
            final.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".tmp-", dir=final.parent))
        except OSError as exc:
            raise SourceProviderError("Cannot prepare the source cache.") from exc
        try:
            self._extract(data, staging, commit_sha)
            try:
                os.rename(staging, final)
            except OSError as exc:
                if final.is_dir():  # another process installed the same snapshot first
                    shutil.rmtree(staging, ignore_errors=True)
                    return
                raise SourceProviderError("Cannot install the source snapshot.") from exc
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def _extract(self, data: bytes, dest: Path, commit_sha: str) -> None:
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                self._extract_members(tar, dest, commit_sha)
        except SourceProviderError:
            raise
        except (
            tarfile.TarError,
            EOFError,
            OSError,
            ValueError,
            UnicodeError,
            OverflowError,
        ) as exc:
            raise SourceProviderError(
                "The repository archive is corrupt or not a gzip tarball.",
                code="source.archive_invalid",
            ) from exc

    def _extract_members(self, tar: tarfile.TarFile, dest: Path, commit_sha: str) -> None:
        top: str | None = None
        members = 0
        total = 0
        written = 0
        for member in tar:
            members += 1
            if members > self._max_files:
                raise _reject("The archive has too many entries.", "source.archive_too_many_files")
            parts = _safe_parts(member.name)
            if top is None:
                top = parts[0]
            elif parts[0] != top:
                raise _reject("The archive has more than one top-level entry.")
            if member.issym() or member.islnk():
                continue
            if member.isdir():
                if len(parts) > 1:
                    _make_dir(dest.joinpath(*parts[1:]))
                continue
            if not member.isreg() or member.issparse():
                raise _reject("The archive has an unsupported entry type.")
            if len(parts) < 2:
                raise _reject("The archive has a file outside a top-level directory.")
            total += member.size
            if total > self._max_total:
                raise _reject(
                    "The archive is over the total size limit.", "source.archive_too_large"
                )
            if member.size > self._max_file:
                logger.debug("skipping oversized archive member (%d bytes)", member.size)
                continue
            self._write_file(tar, member, dest.joinpath(*parts[1:]))
            written += 1
        if top is None or written == 0:
            raise _reject("The archive contains no files.", "source.archive_empty")
        comment = tar.pax_headers.get("comment")
        if comment is not None and _FULL_SHA.fullmatch(comment):
            matches = comment == commit_sha
        else:
            matches = top.endswith(f"-{commit_sha[:7]}")
        if not matches:
            raise _reject("The archive is for a different commit.", "source.archive_mismatch")

    @staticmethod
    def _write_file(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
        source = tar.extractfile(member)
        if source is None:
            raise _reject("The archive has an unreadable entry.")
        _make_dir(target.parent)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(target, flags, _FILE_MODE)
        except FileExistsError as exc:
            raise _reject("The archive has a duplicate or conflicting path.") from exc
        remaining = member.size
        with os.fdopen(fd, "wb") as out:
            while remaining > 0:
                chunk = source.read(min(_CHUNK, remaining))
                if not chunk:
                    raise _reject("The archive is truncated.", "source.archive_invalid")
                out.write(chunk)
                remaining -= len(chunk)


def _make_dir(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, NotADirectoryError) as exc:
        raise _reject("The archive has a duplicate or conflicting path.") from exc


def _reject(message: str, code: str = "source.archive_unsafe") -> SourceProviderError:
    return SourceProviderError(message, code=code)


def _safe_parts(name: str) -> tuple[str, ...]:
    """Split a member name into safe components or reject the archive."""
    if not name or "\x00" in name or "\\" in name or len(name) > _MAX_PATH_LENGTH:
        raise _reject("The archive has an unsafe path.")
    if name.startswith("/") or _DRIVE.match(name):
        raise _reject("The archive has an absolute path.")
    parts = tuple(name.rstrip("/").split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise _reject("The archive has an unsafe path.")
    return parts


__all__ = ["GitHubArchiveSourceProvider"]
