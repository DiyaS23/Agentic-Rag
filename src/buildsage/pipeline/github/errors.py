"""Pipeline-local helpers that turn GitHub HTTP responses into the shared typed errors.

The error classes themselves live in :mod:`buildsage.common.errors` and are reused here. This
module only decides *which* class a response maps to and builds a safe message. Messages carry a
short redacted snippet of the response (GitHub's ``message`` field when present), never the full
body, and never a header.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Final, Literal
from urllib.parse import urlsplit

from buildsage.common.errors import (
    BuildSageError,
    GitHubConfigError,
    GitHubUpstreamError,
    NotFoundError,
    RateLimitedError,
    RepositoryNotAccessibleError,
)
from buildsage.common.redaction import Redactor

Resource = Literal["repository", "run", "job", "log", "archive"]

TRANSIENT_STATUSES: Final[frozenset[int]] = frozenset({502, 503, 504})
_SNIPPET_CHARS: Final = 200
_MOVED_STATUSES: Final[frozenset[int]] = frozenset({301, 302, 307, 308})
_LOCATION_PATH_CHARS: Final = 100


def response_snippet(body: bytes, redactor: Redactor, limit: int = _SNIPPET_CHARS) -> str:
    """Return a short, redacted, single-line description of an error response body.

    GitHub error bodies are JSON with a ``message`` field. When that parses, only the message is
    used. Otherwise the first bytes of the body are used. The result is redacted and capped.
    """
    text = body[:2048].decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("message"), str):
        text = parsed["message"]
    text = " ".join(text.split())
    text = redactor.redact_text(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def map_unfollowed_redirect(
    status: int, location: str | None, redactor: Redactor
) -> BuildSageError:
    """Map a 3xx response on an endpoint where redirects are not followed.

    301, 302, 307 and 308 mean the repository moved or was renamed (GitHub sends 301 for that).
    Any other 3xx is an unexpected upstream answer. Only the redacted, capped *path* of the
    ``Location`` header is ever echoed. Its host, query and fragment are dropped.
    """
    if status not in _MOVED_STATUSES:
        return GitHubUpstreamError(
            f"GitHub returned an unexpected redirect (HTTP {status})",
            details={"status": str(status)},
        )
    hint = ""
    if location:
        try:
            path = urlsplit(location).path
        except ValueError:
            path = ""
        path = " ".join(redactor.redact_text(path).split())
        if path:
            if len(path) > _LOCATION_PATH_CHARS:
                path = path[: _LOCATION_PATH_CHARS - 3] + "..."
            hint = f" (redirected to path {path})"
    return RepositoryNotAccessibleError(
        "The repository was moved or renamed. Use the new owner/name for the repository" + hint,
        details={"status": str(status), "reason": "moved"},
    )


def parse_reset_at(headers: Mapping[str, str]) -> datetime | None:
    """Read ``X-RateLimit-Reset`` (epoch seconds), or ``Retry-After`` (seconds), as a UTC time."""
    raw = headers.get("x-ratelimit-reset")
    if raw is not None:
        try:
            return datetime.fromtimestamp(int(raw), tz=UTC)
        except (ValueError, OverflowError, OSError):
            return None
    retry_after = headers.get("retry-after")
    if retry_after is not None:
        try:
            seconds = int(retry_after)
        except ValueError:
            return None
        return datetime.now(tz=UTC) + timedelta(seconds=max(seconds, 0))
    return None


def is_rate_limited(status: int, headers: Mapping[str, str]) -> bool:
    """Whether a response means the rate limit is exhausted.

    A 429 always does. A 403 does when ``X-RateLimit-Remaining`` is 0 or GitHub sent
    ``Retry-After`` (secondary limit). Header names are case-insensitive in httpx.
    """
    if status == 429:
        return True
    if status != 403:
        return False
    if headers.get("x-ratelimit-remaining", "").strip() == "0":
        return True
    return "retry-after" in headers


def map_error_response(
    status: int,
    headers: Mapping[str, str],
    body: bytes,
    *,
    resource: Resource,
    subject: str,
    redactor: Redactor,
    redirected: bool = False,
) -> BuildSageError:
    """Map a non-success response to a typed error.

    Args:
        status: HTTP status code (>= 400).
        headers: Response headers.
        body: The (bounded) response body, used only for a redacted snippet.
        resource: What was requested. A 404 on ``repository`` means the repository is
            inaccessible. A 404 on ``run``, ``job`` or ``log`` means that object is missing. The
            caller probes the repository first when it needs to tell the two apart.
        subject: Safe text naming the object, for example ``octo/repo`` or ``job 42``.
        redactor: Redactor used for the snippet.
        redirected: The response came from the host a redirect pointed to (log storage), where
            GitHub's repository semantics do not apply.
    """
    detail = response_snippet(body, redactor)
    suffix = f" (GitHub said: {detail})" if detail else ""
    if not redirected and is_rate_limited(status, headers):
        return RateLimitedError(
            "GitHub API rate limit exhausted" + suffix,
            reset_at=parse_reset_at(headers),
        )
    if redirected:
        if status >= 500:
            return GitHubUpstreamError(f"Log storage returned HTTP {status} for {subject}")
        reason = "expired" if status == 410 else "unavailable"
        noun = "archive" if resource == "archive" else "log"
        return NotFoundError(
            f"The {noun} for {subject} is {reason}",
            details={"reason": reason, "status": str(status)},
        )
    if status == 401:
        return GitHubConfigError(
            "The configured GitHub token was rejected; check GITHUB_TOKEN",
            details={"status": "401"},
        )
    if status == 410:
        return NotFoundError(
            f"{subject} has expired and is no longer available",
            details={"reason": "expired", "status": "410"},
        )
    if resource == "repository" and status in (403, 404):
        return RepositoryNotAccessibleError(
            f"Repository {subject} does not exist or is not accessible with the configured "
            "credentials",
            details={"status": str(status)},
        )
    if status == 404:
        details = {"status": "404"}
        if resource in ("log", "archive"):
            details["reason"] = "unavailable"
        return NotFoundError(f"{subject} was not found{suffix}", details=details)
    if status == 403:
        return RepositoryNotAccessibleError(
            "The repository does not exist or is not accessible with the configured credentials",
            details={"status": "403"},
        )
    return GitHubUpstreamError(
        f"GitHub returned HTTP {status} for {subject}{suffix}", details={"status": str(status)}
    )
