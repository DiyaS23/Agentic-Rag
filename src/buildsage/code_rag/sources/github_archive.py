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
* Directories in ``DEFAULT_SKIP_DIRS`` (``.git``, ``node_modules``, ``build``...) and secret files
  (``.env``, ``.env.*``) are never written and do not count toward ``max_archive_files`` or
  ``max_archive_total_bytes``. Regular files over ``max_file_bytes`` are not written either.
  All of them are recorded as skipped (see ``skipped_files``).
* The sum of the declared sizes of the other regular files must stay within
  ``max_archive_total_bytes`` and their number (with directories and links) within
  ``max_archive_files``, otherwise the archive is rejected.
* The single top-level directory GitHub adds (``owner-repo-shortsha/``) is stripped. More than
  one top-level name, or a file at the top level, is rejected.
* Two entries whose paths differ only by case or Unicode normalization (``A.java`` and
  ``a.java``, ``A/`` and ``a/``) reject the archive with ``source.archive_case_collision``.
  The check uses a case-folded, NFC-normalized key and runs before anything is written, so the
  outcome is the same on every file system. Rejecting is preferred over dropping one of the
  entries, because a silently missing file looks like absent code to the investigation.
* The snapshot identity is checked: the pax comment (the commit SHA GitHub writes) or, when it is
  missing, the ``-<first 7 SHA characters>`` suffix of the top-level directory must match.

Memory and decompression bounds (tar metadata records are not covered by the member size limits):

* The downloaded bytes are written to a temporary file at once and extracted from that file.
* The gzip stream is read through ``_CappedGzipReader``. It refuses any single read larger than
  ``_MAX_READ_BYTES`` and stops once more than ``2 * max_archive_total_bytes`` plus header
  allowances have been decompressed (data, headers, metadata and padding together, including data
  of skipped entries that is decompressed and discarded).
* ``tarfile`` reads a PAX or GNU long-name record in one piece. ``_bounded_tarinfo`` checks the
  declared size of each such record before it is read: at most ``_MAX_METADATA_RECORD_BYTES`` per
  record, ``_MAX_METADATA_TOTAL_BYTES`` in total and a bounded record count. GNU sparse headers
  are rejected before their maps are read. File data is copied to disk in ``_CHUNK`` sized pieces.

Cache and crash safety:

* Extraction happens in a temporary directory beside the final cache directory. On success a
  marker file ``<sha>.snapshot.json`` (repository, SHA, file count, format version, skipped list)
  is written and fsynced next to the snapshot, then the directory is renamed into place.
  The marker is a sibling and not inside the tree, so ``LocalDirectorySource`` never lists it.
* A cached directory is reused only if the marker exists, matches repository and SHA, and the
  number of regular files in the directory equals the marker's count. Otherwise the directory is
  removed (without following symlinks, only under the cache root) and fetched again.
* Temporary ``.tmp-*`` entries older than ``stale_staging_age_s`` are removed before a fetch.
  Fresh ones may belong to a concurrent fetch and are left alone.

Error messages never contain file contents or tokens. They do not name archive members.
"""

from __future__ import annotations

import errno
import gzip
import json
import logging
import os
import re
import shutil
import stat
import tarfile
import tempfile
import time
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Final, Literal, cast

from buildsage.code_rag.secrets import is_secret_name
from buildsage.code_rag.sources.local import DEFAULT_SKIP_DIRS, LocalDirectorySource
from buildsage.common.errors import SourceProviderError
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import GitHubClient

logger = logging.getLogger(__name__)

_FULL_SHA: Final = re.compile(r"^[0-9a-f]{40}$")
_DRIVE: Final = re.compile(r"^[A-Za-z]:")
_MAX_PATH_LENGTH: Final = 1024
_CHUNK: Final = 1 << 15
_FILE_MODE: Final = 0o644
_MARKER_FORMAT: Final = 1
_MARKER_SUFFIX: Final = ".snapshot.json"
_MAX_MARKER_BYTES: Final = 1 << 20
_STAGING_PREFIX: Final = ".tmp-"
_STALE_STAGING_AGE_S: Final = 3600.0
_MAX_RECORDED_SKIPS: Final = 1000

# Bounds on what tarfile may buffer or decompress (see the module docstring).
_MAX_READ_BYTES: Final = 1 << 20
_MAX_METADATA_RECORD_BYTES: Final = 16 * 1024
_MAX_METADATA_TOTAL_BYTES: Final = 8 * 1024 * 1024
_MIN_METADATA_RECORDS: Final = 1000
_PER_ENTRY_ALLOWANCE: Final = 2048

SkipReason = Literal["too_large", "secret_file", "skipped_dir"]
_SKIP_REASONS: Final = frozenset({"too_large", "secret_file", "skipped_dir"})


@dataclass(frozen=True, slots=True)
class ArchiveSkippedFile:
    """An archive entry that was not extracted.

    ``path`` is relative to the repository root. For ``skipped_dir`` it is the skipped directory
    itself (with a trailing ``/``), not each file below it.
    """

    path: str
    reason: SkipReason


@dataclass(slots=True)
class _Extraction:
    file_count: int = 0
    skipped: list[ArchiveSkippedFile] = field(default_factory=list)
    skipped_total: int = 0

    def record(self, path: str, reason: SkipReason) -> None:
        self.skipped_total += 1
        if len(self.skipped) < _MAX_RECORDED_SKIPS:
            self.skipped.append(ArchiveSkippedFile(path, reason))


@dataclass(slots=True)
class _MetadataBudget:
    max_records: int
    records: int = 0
    total: int = 0

    def note(self, size: int) -> None:
        self.records += 1
        self.total += max(size, 0)
        if size > _MAX_METADATA_RECORD_BYTES or self.total > _MAX_METADATA_TOTAL_BYTES:
            raise _reject(
                "The archive has an oversized metadata record.", "source.archive_too_large"
            )
        if self.records > self.max_records:
            raise _reject("The archive has too many metadata records.", "source.archive_too_large")


class _CappedGzipReader:
    """Read-only, forward-only file object over a gzip stream with a decompressed-bytes cap.

    ``tarfile`` needs ``read``, ``tell`` and a ``seek`` that only moves forward here. Seeking
    forward reads and discards in small pieces, and those bytes count toward the cap.
    """

    def __init__(self, raw: IO[bytes], *, max_bytes: int) -> None:
        self._gz = gzip.GzipFile(fileobj=raw, mode="rb")
        self._max = max_bytes
        self._pos = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0 or size > _MAX_READ_BYTES:
            raise _reject("The archive asks for an oversized read.", "source.archive_too_large")
        data = self._gz.read(min(size, self._max - self._pos + 1))
        self._pos += len(data)
        if self._pos > self._max:
            raise _reject(
                "The archive is over the decompressed size limit.", "source.archive_too_large"
            )
        return data

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence != os.SEEK_SET or offset < self._pos:
            raise _reject("The archive cannot be read out of order.", "source.archive_invalid")
        while self._pos < offset:
            if not self.read(min(_CHUNK, offset - self._pos)):
                break  # end of stream: tarfile notices that the data ended early
        return self._pos

    def close(self) -> None:
        self._gz.close()


def _bounded_tarinfo(budget: _MetadataBudget) -> type[tarfile.TarInfo]:
    """Return a ``TarInfo`` class that checks record sizes before ``tarfile`` reads them.

    ``tarfile`` reads the payload of PAX (``x``, ``g``) and GNU long-name (``L``, ``K``) records
    with one ``read(size)`` and keeps it in memory. The overrides look at the declared size first.
    If a future Python renames these private hooks the overrides stop running, and the read-size
    cap in ``_CappedGzipReader`` still refuses the oversized read.
    """

    class _BoundedTarInfo(tarfile.TarInfo):
        def _proc_gnulong(self, tarfile: Any) -> Any:
            budget.note(self.size)
            return super()._proc_gnulong(tarfile)  # type: ignore[misc]

        def _proc_pax(self, tarfile: Any) -> Any:
            budget.note(self.size)
            return super()._proc_pax(tarfile)  # type: ignore[misc]

        def _proc_sparse(self, tarfile: Any) -> Any:
            raise _reject("The archive has an unsupported entry type.")

        def _proc_gnusparse_10(self, *args: Any) -> Any:
            raise _reject("The archive has an unsupported entry type.")

    return _BoundedTarInfo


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
        stale_staging_age_s: Age after which a leftover ``.tmp-*`` entry is removed.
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
        stale_staging_age_s: float = _STALE_STAGING_AGE_S,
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
        self._stale_age = stale_staging_age_s
        self._decompressed_cap = (
            2 * self._max_total + self._max_files * _PER_ENTRY_ALLOWANCE + _MAX_METADATA_TOTAL_BYTES
        )
        self._max_metadata_records = max(_MIN_METADATA_RECORDS, 4 * self._max_files)

    def fetch(self, repository: RepositoryRef, commit_sha: str) -> LocalDirectorySource:
        """Return the snapshot of ``repository`` at ``commit_sha``, downloading it if needed.

        A complete snapshot already in the cache is reused without a request. A directory
        without a matching marker is removed and fetched again.

        Raises:
            SourceProviderError: The SHA is not a full lowercase 40-hex commit SHA, the repository
                does not match its own validated name, or the archive is unsafe, too large, empty,
                corrupt or for another commit.
            BuildSageError: GitHub errors from the client (not found, rate limit, timeout...).
        """
        self._validate(repository, commit_sha)
        final = self._snapshot_dir(repository, commit_sha)
        marker = _marker_path(final)
        self._sweep_stale_staging()
        if self._is_complete(repository, commit_sha, final, marker):
            return LocalDirectorySource(repository, commit_sha, final)
        self._discard(final, marker)
        archive = self._download_to_file(repository, commit_sha, final.parent)
        try:
            self._install(archive, final, marker, repository, commit_sha)
        finally:
            _unlink(archive)
        return LocalDirectorySource(repository, commit_sha, final)

    def skipped_files(
        self, repository: RepositoryRef, commit_sha: str
    ) -> tuple[ArchiveSkippedFile, ...]:
        """Return the entries that were not extracted for a cached snapshot.

        The list is persisted with the snapshot (at most 1000 entries). Files inside a skipped
        directory are represented by the directory.

        Raises:
            SourceProviderError: The SHA or repository is invalid, or no complete snapshot is
                cached (code ``source.not_cached``).
        """
        self._validate(repository, commit_sha)
        final = self._snapshot_dir(repository, commit_sha)
        marker = _marker_path(final)
        meta = self._read_marker(repository, commit_sha, final, marker)
        if meta is None:
            raise SourceProviderError("No complete snapshot is cached.", code="source.not_cached")
        return _parse_skipped(meta.get("skipped"))

    # ------------------------------------------------------------------ validation and paths
    @staticmethod
    def _validate(repository: RepositoryRef, commit_sha: str) -> None:
        if not _FULL_SHA.fullmatch(commit_sha):
            raise SourceProviderError(
                "A full 40-character commit SHA is required.", code="source.invalid_commit"
            )
        if repository.full_name != f"{repository.owner}/{repository.name}" or repository.name in {
            ".",
            "..",
        }:
            raise SourceProviderError("Invalid repository.", code="source.invalid_repository")

    def _snapshot_dir(self, repository: RepositoryRef, commit_sha: str) -> Path:
        # Owner and name are validated by ``RepositoryRef``. Lowercase them: GitHub treats them
        # case-insensitively and some filesystems do too.
        return self._cache / repository.owner.lower() / repository.name.lower() / commit_sha

    def _ensure_parent(self, parent: Path) -> None:
        """Create the repository directory, refusing symlinked owner or name directories."""
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SourceProviderError("Cannot prepare the source cache.") from exc
        for part in (parent, parent.parent):
            if part.is_symlink():
                raise SourceProviderError(
                    "The source cache contains a symbolic link.", code="source.cache_unsafe"
                )

    # ------------------------------------------------------------------ cache state
    def _read_marker(
        self, repository: RepositoryRef, commit_sha: str, final: Path, marker: Path
    ) -> dict[str, Any] | None:
        """Return the marker contents if the snapshot is complete, else ``None``."""
        try:
            if not stat.S_ISDIR(os.lstat(final).st_mode):
                return None
            info = os.lstat(marker)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_MARKER_BYTES:
                return None
            meta = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None
        count = meta.get("file_count")
        if (
            meta.get("format") != _MARKER_FORMAT
            or meta.get("repository") != repository.full_name
            or meta.get("commit_sha") != commit_sha
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
        ):
            return None
        if _count_regular_files(final, count + 1) != count:
            return None
        return meta

    def _is_complete(
        self, repository: RepositoryRef, commit_sha: str, final: Path, marker: Path
    ) -> bool:
        return self._read_marker(repository, commit_sha, final, marker) is not None

    def _discard(self, final: Path, marker: Path) -> None:
        """Remove an existing but incomplete snapshot directory and its marker."""
        try:
            present = os.path.lexists(final)
        except OSError:
            present = False
        if not present:
            return
        self._check_inside_cache(final)
        try:
            _remove(final)
            _unlink(marker)
        except OSError as exc:
            raise _os_error(exc) from exc
        logger.info("removed an incomplete source snapshot from the cache")

    def _check_inside_cache(self, path: Path) -> None:
        """Refuse to delete anything whose parent directories leave the cache root."""
        try:
            root = self._cache.resolve()
            parent = path.parent.resolve()
        except OSError as exc:
            raise _os_error(exc) from exc
        if not parent.is_relative_to(root) or path.parent.is_symlink():
            raise SourceProviderError(
                "The source cache contains a symbolic link.", code="source.cache_unsafe"
            )

    def _sweep_stale_staging(self) -> None:
        """Remove ``.tmp-*`` leftovers of crashed fetches that are older than the limit."""
        cutoff = time.time() - self._stale_age
        for owner in _subdirs(self._cache):
            for name in _subdirs(owner):
                try:
                    entries = list(os.scandir(name))
                except OSError:
                    continue
                for entry in entries:
                    if not entry.name.startswith(_STAGING_PREFIX):
                        continue
                    try:
                        if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                            continue
                        _remove(Path(entry.path))
                        logger.info("removed a stale source cache staging entry")
                    except OSError:
                        logger.debug("could not remove a stale staging entry", exc_info=True)

    # ------------------------------------------------------------------ download and install
    def _download_to_file(
        self, repository: RepositoryRef, commit_sha: str, directory: Path
    ) -> Path:
        """Download the archive and write it to a temporary file, keeping no copy in memory."""
        data = self._client.download_repository_archive(
            repository, commit_sha, max_bytes=self._max_archive
        )
        if len(data) > self._max_archive:
            raise SourceProviderError(
                "The repository archive is over the download size limit.",
                code="source.archive_too_large",
            )
        self._ensure_parent(directory)
        try:
            fd, name = tempfile.mkstemp(prefix=f"{_STAGING_PREFIX}archive-", dir=directory)
        except OSError as exc:
            raise _os_error(exc) from exc
        path = Path(name)
        view = memoryview(data)
        try:
            with os.fdopen(fd, "wb") as out:
                for start in range(0, len(view), _CHUNK):
                    out.write(view[start : start + _CHUNK])
        except OSError as exc:
            _unlink(path)
            raise _os_error(exc) from exc
        except BaseException:
            _unlink(path)
            raise
        finally:
            view.release()
        return path

    def _install(
        self, archive: Path, final: Path, marker: Path, repository: RepositoryRef, commit_sha: str
    ) -> None:
        try:
            staging = Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=final.parent))
        except OSError as exc:
            raise SourceProviderError("Cannot prepare the source cache.") from exc
        wrote_marker = False
        try:
            result = self._extract(archive, staging, commit_sha)
            _write_marker(marker, repository, commit_sha, result)
            wrote_marker = True
            try:
                os.rename(staging, final)
            except OSError as exc:
                if final.is_dir():  # another process installed the same snapshot first
                    shutil.rmtree(staging, ignore_errors=True)
                    return
                raise SourceProviderError("Cannot install the source snapshot.") from exc
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            if wrote_marker and not final.is_dir():
                _unlink(marker)
            raise

    # ------------------------------------------------------------------ extraction
    def _extract(self, archive: Path, dest: Path, commit_sha: str) -> _Extraction:
        budget = _MetadataBudget(self._max_metadata_records)
        try:
            with open(archive, "rb") as raw:
                reader = _CappedGzipReader(raw, max_bytes=self._decompressed_cap)
                with tarfile.open(
                    fileobj=cast(IO[bytes], reader),
                    mode="r:",
                    tarinfo=_bounded_tarinfo(budget),
                ) as tar:
                    return self._extract_members(tar, dest, commit_sha)
        except SourceProviderError:
            raise
        except (tarfile.TarError, EOFError, zlib.error, ValueError, UnicodeError, OverflowError):
            raise _invalid() from None
        except gzip.BadGzipFile:
            raise _invalid() from None
        except OSError as exc:
            raise _os_error(exc) from exc

    def _extract_members(self, tar: tarfile.TarFile, dest: Path, commit_sha: str) -> _Extraction:
        result = _Extraction()
        registry = _PathRegistry()
        top: str | None = None
        entries = 0
        total = 0
        last_skipped_dir = ""
        while (member := tar.next()) is not None:
            tar.members.clear()  # type: ignore[attr-defined]  # keep no per-member state
            parts = _safe_parts(member.name)
            if top is None:
                top = parts[0]
            elif parts[0] != top:
                raise _reject("The archive has more than one top-level entry.")
            is_link = member.issym() or member.islnk()
            if not is_link and not member.isdir():
                if not member.isreg() or member.issparse():
                    raise _reject("The archive has an unsupported entry type.")
                if len(parts) < 2:
                    raise _reject("The archive has a file outside a top-level directory.")
            rel = parts[1:]
            if not rel:
                continue
            dir_parts = rel if member.isdir() else rel[:-1]
            skip_at = next((i for i, p in enumerate(dir_parts) if p in DEFAULT_SKIP_DIRS), None)
            if skip_at is not None:
                prefix = "/".join(rel[: skip_at + 1]) + "/"
                if prefix != last_skipped_dir:
                    result.record(prefix, "skipped_dir")
                    last_skipped_dir = prefix
                continue
            if member.isreg() and is_secret_name("/".join(rel)):
                result.record("/".join(rel), "secret_file")
                continue
            entries += 1
            if entries > self._max_files:
                raise _reject("The archive has too many entries.", "source.archive_too_many_files")
            if is_link:
                continue
            if member.isdir():
                registry.add(rel, is_dir=True)
                _make_dir(dest.joinpath(*rel))
                continue
            total += member.size
            if total > self._max_total:
                raise _reject(
                    "The archive is over the total size limit.", "source.archive_too_large"
                )
            if member.size > self._max_file:
                result.record("/".join(rel), "too_large")
                continue
            registry.add(rel, is_dir=False)
            self._write_file(tar, member, dest.joinpath(*rel))
            result.file_count += 1
        if top is None or result.file_count == 0:
            raise _reject("The archive contains no files.", "source.archive_empty")
        comment = tar.pax_headers.get("comment")
        if comment is not None and _FULL_SHA.fullmatch(comment):
            matches = comment == commit_sha
        else:
            matches = top.endswith(f"-{commit_sha[:7]}")
        if not matches:
            raise _reject("The archive is for a different commit.", "source.archive_mismatch")
        if result.skipped_total:
            logger.info(
                "archive entries skipped: %d (too large, secret or in skipped directories)",
                result.skipped_total,
            )
        return result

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
        except OSError as exc:
            raise _os_error(exc) from exc
        remaining = member.size
        with os.fdopen(fd, "wb") as out:
            while remaining > 0:
                chunk = source.read(min(_CHUNK, remaining))
                if not chunk:
                    raise _reject("The archive is truncated.", "source.archive_invalid")
                out.write(chunk)
                remaining -= len(chunk)


class _PathRegistry:
    """Detects duplicate and case or Unicode-normalization colliding paths before writing."""

    def __init__(self) -> None:
        self._seen: dict[str, tuple[str, bool]] = {}

    def add(self, rel: tuple[str, ...], *, is_dir: bool) -> None:
        folded: list[str] = []
        for depth in range(1, len(rel) + 1):
            folded.append(_fold(rel[depth - 1]))
            key = "/".join(folded)
            original = "/".join(rel[:depth])
            leaf_is_dir = is_dir or depth < len(rel)
            previous = self._seen.get(key)
            if previous is None:
                self._seen[key] = (original, leaf_is_dir)
            elif previous[0] != original:
                raise _reject(
                    "The archive has paths that differ only by case or Unicode form.",
                    "source.archive_case_collision",
                )
            elif not (previous[1] and leaf_is_dir):
                raise _reject("The archive has a duplicate or conflicting path.")


def _fold(part: str) -> str:
    normalized = unicodedata.normalize("NFC", part)
    return unicodedata.normalize("NFC", normalized.casefold())


# ---------------------------------------------------------------------------- helpers
def _marker_path(final: Path) -> Path:
    return final.with_name(final.name + _MARKER_SUFFIX)


def _write_marker(
    marker: Path, repository: RepositoryRef, commit_sha: str, result: _Extraction
) -> None:
    document = {
        "format": _MARKER_FORMAT,
        "repository": repository.full_name,
        "commit_sha": commit_sha,
        "file_count": result.file_count,
        "skipped_total": result.skipped_total,
        "skipped": [{"path": s.path, "reason": s.reason} for s in result.skipped],
    }
    temp = marker.with_name(f"{_STAGING_PREFIX}marker-{os.getpid()}-{time.monotonic_ns()}")
    try:
        with open(temp, "w", encoding="utf-8") as out:
            json.dump(document, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, marker)
    except OSError as exc:
        _unlink(temp)
        raise _os_error(exc) from exc
    try:
        dir_fd = os.open(marker.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        logger.debug("could not fsync the cache directory")
    finally:
        os.close(dir_fd)


def _parse_skipped(raw: object) -> tuple[ArchiveSkippedFile, ...]:
    if not isinstance(raw, list):
        return ()
    found: list[ArchiveSkippedFile] = []
    for item in raw:
        if isinstance(item, dict):
            path, reason = item.get("path"), item.get("reason")
            if isinstance(path, str) and reason in _SKIP_REASONS:
                found.append(ArchiveSkippedFile(path, cast(SkipReason, reason)))
    return tuple(found)


def _count_regular_files(root: Path, limit: int) -> int:
    """Count regular files below ``root`` without following links; -1 for anything unexpected."""
    count = 0
    stack = [root]
    try:
        while stack:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    if entry.is_symlink():
                        return -1
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        count += 1
                        if count >= limit:
                            return count
                    else:
                        return -1
    except OSError:
        return -1
    return count


def _subdirs(path: Path) -> list[Path]:
    try:
        with os.scandir(path) as it:
            return [Path(e.path) for e in it if e.is_dir(follow_symlinks=False)]
    except OSError:
        return []


def _remove(path: Path) -> None:
    """Delete a file, a symlink (not its target) or a directory tree."""
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.debug("could not remove a temporary file", exc_info=True)


def _make_dir(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, NotADirectoryError) as exc:
        raise _reject("The archive has a duplicate or conflicting path.") from exc
    except OSError as exc:
        raise _os_error(exc) from exc


def _os_error(exc: OSError) -> SourceProviderError:
    if exc.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}:
        return SourceProviderError(
            "Not enough disk space to store the source snapshot.", code="source.disk_full"
        )
    if exc.errno == errno.ENAMETOOLONG:
        return _reject("The archive has a path component that is too long for the file system.")
    return SourceProviderError("Cannot read or write the source cache.", code="source.io_error")


def _invalid() -> SourceProviderError:
    return SourceProviderError(
        "The repository archive is corrupt or not a gzip tarball.", code="source.archive_invalid"
    )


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


__all__ = ["ArchiveSkippedFile", "GitHubArchiveSourceProvider"]
