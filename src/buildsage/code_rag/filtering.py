"""File filter stage of the Code-Aware RAG pipeline (requirements 6.10 and 12.5).

The filter decides which files of a source snapshot are indexed. Every file is either included
(with a ``file_kind``) or reported as skipped with a reason from a closed set.

Scope default (pending OD-8): ``FileFilterConfig.default()`` implements the *recommended* OD-8
scope: Java structure files plus build, container, configuration and workflow files for the
fallback chunker. OD-8 has not been approved yet. The scope lives only in ``FileFilterConfig``
data, so changing the decision means changing the config, not the filter logic.

Decision order for one file:

1. ``secret_file``: the base name matches a secret pattern (``.env``, ``.env.*``) and is not an
   allowed exception (``.env.example``). Checked first, so a secret file is never read.
2. ``not_included``: matches an exclude glob, or no include rule matches.
3. ``too_large``: ``size_bytes`` is over ``max_file_bytes`` (checked before reading).
4. ``unreadable``: ``provider.read_file`` raised ``SourceProviderError``.
5. ``binary``: a NUL byte appears in the first 8 KB.

Include rules are tried in this order, and the first match gives the kind: ``include_globs``
(full path), ``include_names`` (base name, glob allowed), ``include_extensions`` (base name
suffix). Matching is case-sensitive. Only ``SourceProviderError`` from ``read_file`` is handled.

Design choice: included files carry their bytes (``IncludedFile.content``), so later stages need
no second read. The filter holds all included content in memory, which is bounded by the number of
files times ``max_file_bytes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Literal, get_args

from buildsage.code_rag.secrets import DEFAULT_SECRET_EXCEPTIONS, DEFAULT_SECRET_GLOBS
from buildsage.common.errors import SourceProviderError
from buildsage.common.settings import load_settings
from buildsage.contracts.protocols import SourceProvider

FileKind = Literal["java", "build", "container", "config", "workflow"]
SkipReason = Literal["not_included", "too_large", "binary", "unreadable", "secret_file"]

FILE_KINDS: tuple[str, ...] = get_args(FileKind)
SKIP_REASONS: tuple[str, ...] = get_args(SkipReason)

BINARY_SNIFF_BYTES = 8192

_Rule = tuple[str, FileKind]


@dataclass(frozen=True, slots=True)
class FileFilterConfig:
    """Immutable filter rules.

    Attributes:
        include_extensions: ``(suffix, kind)`` pairs matched against the end of the base name.
        include_names: ``(pattern, kind)`` pairs matched against the base name (globs allowed).
        include_globs: ``(pattern, kind)`` pairs matched against the full relative path.
        exclude_globs: Patterns matched against the full path and the base name. A match skips
            the file as ``not_included``, even if an include rule matches.
        secret_globs: Base name patterns for files that may hold secrets.
        secret_exceptions: Base names that are not secret even if a secret pattern matches.
        max_file_bytes: Files over this size are skipped as ``too_large``.
    """

    include_extensions: tuple[_Rule, ...]
    include_names: tuple[_Rule, ...]
    include_globs: tuple[_Rule, ...]
    exclude_globs: tuple[str, ...]
    max_file_bytes: int
    secret_globs: tuple[str, ...] = ()
    secret_exceptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive.")
        rules = (*self.include_extensions, *self.include_names, *self.include_globs)
        for _, kind in rules:
            if kind not in FILE_KINDS:
                raise ValueError(f"Unknown file kind: {kind!r}")

    @classmethod
    def default(cls, max_file_bytes: int | None = None) -> FileFilterConfig:
        """The recommended OD-8 scope (pending approval).

        ``max_file_bytes`` defaults to the ``max_file_bytes`` setting.
        """
        limit = max_file_bytes if max_file_bytes is not None else _settings_limit()
        return cls(
            include_extensions=(
                (".java", "java"),
                (".properties", "config"),
                (".yml", "config"),
                (".yaml", "config"),
                (".dockerfile", "container"),
            ),
            include_names=(
                ("pom.xml", "build"),
                ("build.gradle", "build"),
                ("build.gradle.kts", "build"),
                ("settings.gradle", "build"),
                ("gradle.properties", "build"),
                ("Dockerfile", "container"),
                ("Dockerfile.*", "container"),
                ("docker-compose.yml", "container"),
                ("docker-compose.yaml", "container"),
                (".dockerignore", "container"),
                (".env.example", "config"),
            ),
            include_globs=(
                (".github/workflows/*.yml", "workflow"),
                (".github/workflows/*.yaml", "workflow"),
            ),
            exclude_globs=(),
            max_file_bytes=limit,
            secret_globs=DEFAULT_SECRET_GLOBS,
            secret_exceptions=DEFAULT_SECRET_EXCEPTIONS,
        )


@dataclass(frozen=True, slots=True)
class IncludedFile:
    """A file that passed the filter, with its bytes."""

    path: str
    size_bytes: int
    file_kind: FileKind
    content: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class SkippedFile:
    """A file that did not pass the filter, with the reason."""

    path: str
    reason: SkipReason


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Outcome of filtering a snapshot. Both tuples are sorted by path."""

    included: tuple[IncludedFile, ...]
    skipped: tuple[SkippedFile, ...]


class FileFilter:
    """Applies a ``FileFilterConfig`` to a ``SourceProvider``."""

    def __init__(self, config: FileFilterConfig | None = None) -> None:
        self._config = config if config is not None else FileFilterConfig.default()

    @property
    def config(self) -> FileFilterConfig:
        """The rules in use."""
        return self._config

    def filter(self, provider: SourceProvider) -> FilterResult:
        """Classify every file of the snapshot.

        Raises:
            SourceProviderError: The snapshot cannot be listed.
        """
        config = self._config
        included: list[IncludedFile] = []
        skipped: list[SkippedFile] = []
        for info in sorted(provider.list_files(), key=lambda item: item.path):
            path = info.path
            if _is_secret(path, config):
                skipped.append(SkippedFile(path, "secret_file"))
                continue
            kind = _classify(path, config)
            if kind is None:
                skipped.append(SkippedFile(path, "not_included"))
                continue
            if info.size_bytes > config.max_file_bytes:
                skipped.append(SkippedFile(path, "too_large"))
                continue
            try:
                data = provider.read_file(path)
            except SourceProviderError:
                skipped.append(SkippedFile(path, "unreadable"))
                continue
            if b"\x00" in data[:BINARY_SNIFF_BYTES]:
                skipped.append(SkippedFile(path, "binary"))
                continue
            included.append(IncludedFile(path, info.size_bytes, kind, data))
        return FilterResult(included=tuple(included), skipped=tuple(skipped))


def _base_name(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _is_secret(path: str, config: FileFilterConfig) -> bool:
    name = _base_name(path)
    if name in config.secret_exceptions:
        return False
    return any(fnmatchcase(name, pattern) for pattern in config.secret_globs)


def _classify(path: str, config: FileFilterConfig) -> FileKind | None:
    name = _base_name(path)
    if any(fnmatchcase(path, p) or fnmatchcase(name, p) for p in config.exclude_globs):
        return None
    for pattern, kind in config.include_globs:
        if fnmatchcase(path, pattern):
            return kind
    for pattern, kind in config.include_names:
        if fnmatchcase(name, pattern):
            return kind
    for suffix, kind in config.include_extensions:
        if name.endswith(suffix):
            return kind
    return None


def _settings_limit() -> int:
    return load_settings(env_file=None).max_file_bytes


__all__ = [
    "BINARY_SNIFF_BYTES",
    "FILE_KINDS",
    "SKIP_REASONS",
    "FileFilter",
    "FileFilterConfig",
    "FileKind",
    "FilterResult",
    "IncludedFile",
    "SkipReason",
    "SkippedFile",
]
