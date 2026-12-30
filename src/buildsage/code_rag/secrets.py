"""Default secret file name rule shared by the file filter and the source providers."""

from __future__ import annotations

from collections.abc import Collection
from fnmatch import fnmatchcase

DEFAULT_SECRET_GLOBS: tuple[str, ...] = (".env", ".env.*")
DEFAULT_SECRET_EXCEPTIONS: tuple[str, ...] = (".env.example",)


def is_secret_name(
    path: str,
    secret_globs: Collection[str] = DEFAULT_SECRET_GLOBS,
    secret_exceptions: Collection[str] = DEFAULT_SECRET_EXCEPTIONS,
) -> bool:
    """Return True if the base name of ``path`` matches a secret pattern and is not an exception.

    Matching is case-sensitive.
    """
    name = path.rsplit("/", 1)[-1]
    if name in secret_exceptions:
        return False
    return any(fnmatchcase(name, pattern) for pattern in secret_globs)


__all__ = ["DEFAULT_SECRET_EXCEPTIONS", "DEFAULT_SECRET_GLOBS", "is_secret_name"]
