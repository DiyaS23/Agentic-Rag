"""Read-only GitHub REST client (FR-01).

``HttpGitHubClient`` implements :class:`buildsage.contracts.protocols.GitHubClient`.

Safety properties:

* GET only. Every request goes through :meth:`HttpGitHubClient._get`. No other HTTP method is
  used anywhere in this module.
* The token is read from ``Settings.github_token`` when a request is made and is sent only in the
  ``Authorization`` header of that request. It is never stored on the ``httpx.Client`` (so an
  injected client carries no credential), never logged, and never put in an error message.
* Redirects are followed by hand (log and repository archive downloads only). The
  ``Authorization`` header is sent only to the same origin as the request that was redirected,
  and redirect targets must be HTTPS. Archive redirects may only go to ``codeload.github.com`` or
  to the API's own origin. Any other target raises ``GitHubUpstreamError`` and no request is
  sent to it.
* Every request has a timeout (see "Timeouts" below). Only transient failures (connection errors,
  timeouts, 502, 503, 504) are retried, with exponential backoff and jitter, up to
  ``github_max_retries`` times.
* URL paths are built from fields that were validated again here, and from positive integer IDs.

Timeouts (review risk R7): ``httpx.Timeout(github_timeout_s)`` limits each connect, read and write
operation separately, not the whole response. A server that sends one byte just before each read
timeout could keep a response open for far longer than ``github_timeout_s``, and retries multiply
that. So every JSON API call also has a per-attempt wall-clock deadline of ``github_timeout_s``,
measured from the start of the attempt with an injectable monotonic clock. It is checked as each
body chunk arrives. When it has passed, the attempt is aborted and handled as any other timeout:
``GitHubTimeoutError`` after the retries (``github_max_retries``) are used up, with backoff between.

Decision (a): the deadline is NOT applied to log downloads. A log can be up to ``max_log_bytes``
(10 MB by default), and 30 s for 10 MB needs about 2.7 Mbit/s sustained. On a slower link a
legitimate download would fail on every retry, and the log is the main evidence for an
investigation. The existing settings cannot give both small JSON calls and large logs a suitable
single value, and this module may not add a setting. Log downloads keep the per-operation timeout
and the ``max_log_bytes + 1`` size cap. Residual risk: a slow-drip log server can hold one
attempt open for up to roughly ``max_log_bytes`` times ``github_timeout_s`` (bounded by the byte
cap, not by time), per attempt. Recommendations for joint review, both needing new settings in
``common/settings.py``: a separate log-download deadline (for example scaled to ``max_log_bytes``)
and a total deadline across all attempts of one request. Neither is implemented here.

Archive downloads have their own wall-clock limit, ``Settings.archive_download_timeout_s``. It
covers the whole download: every redirect hop, every retry and every backoff. When it has passed,
``GitHubTimeoutError`` is raised and nothing is retried.

Log size behaviour (decision for task 6.6): ``download_job_log`` streams the body and stops after
``Settings.max_log_bytes + 1`` bytes. It never raises for an oversized log and never truncates
silently: if the returned value is longer than ``max_log_bytes``, the log exceeded the limit and
the bytes returned are only the first ``max_log_bytes + 1`` of it. The log collector (6.6) decides
what to keep (head and tail windows) and sets the truncation flag. If it needs a tail window it
must fetch it separately.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final
from urllib.parse import urljoin

import httpx
from pydantic import ValidationError

from buildsage.common.errors import (
    BuildSageError,
    GitHubConfigError,
    GitHubTimeoutError,
    GitHubUpstreamError,
    RepositoryNotAccessibleError,
)
from buildsage.common.redaction import Redactor
from buildsage.common.settings import Settings
from buildsage.contracts.pipeline import (
    JobStep,
    RepositoryRef,
    WorkflowJob,
    WorkflowRun,
)
from buildsage.pipeline.github.errors import (
    TRANSIENT_STATUSES,
    Resource,
    map_error_response,
    map_unfollowed_redirect,
)

logger = logging.getLogger(__name__)

_OWNER_RE: Final = re.compile(r"^[A-Za-z0-9-]{1,39}$")
_NAME_RE: Final = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_REF_RE: Final = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_MAX_JSON_BYTES: Final = 10_000_000
_MAX_REDIRECTS: Final = 3
_REDIRECT_STATUSES: Final = frozenset({301, 302, 303, 307, 308})
_JOBS_PER_PAGE: Final = 100
_MAX_JOB_PAGES: Final = 10
_API_VERSION: Final = "2022-11-28"
_ARCHIVE_REDIRECT_HOSTS: Final = frozenset({"codeload.github.com"})
_HTTPS_PORTS: Final = (None, 443)

SleepFn = Callable[[float], None]
JitterFn = Callable[[], float]
ClockFn = Callable[[], float]


class _DeadlineExceededError(httpx.TimeoutException):
    """The per-attempt wall-clock deadline passed while the body was being read."""


@dataclass(frozen=True, slots=True)
class _Reply:
    """A fully read, size-bounded response."""

    status: int
    headers: httpx.Headers
    body: bytes
    overflow: bool
    redirected: bool


def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
    port = url.port
    if port is None:
        port = {"https": 443, "http": 80}.get(url.scheme)
    return url.scheme, url.host, port


def _redirect_allowed(
    target: httpx.URL, hosts: frozenset[str], api_origin: tuple[str, str, int | None]
) -> bool:
    """True if ``target`` is HTTPS on an allowed host (default port) or on the API's origin."""
    if _origin(target) == api_origin:
        return True
    return target.scheme == "https" and target.host in hosts and target.port in _HTTPS_PORTS


class HttpGitHubClient:
    """``GitHubClient`` backed by the GitHub REST API over ``httpx``.

    Args:
        settings: Application settings (token, base URL, timeout, retries, limits).
        http_client: Optional ``httpx.Client`` (tests pass one with ``httpx.MockTransport``). When
            omitted the client creates and owns one. Its default headers are never used for
            credentials.
        sleep: Function used to wait between retries. Tests inject a recorder.
        jitter: Function returning a float in ``[0, 1)`` used for backoff jitter.
        clock: Monotonic clock (seconds) used for the per-attempt deadline. Tests inject a fake.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        sleep: SleepFn = time.sleep,
        jitter: JitterFn = random.random,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._settings = settings
        self._base_url = settings.github_api_base_url.rstrip("/")
        self._redactor = Redactor.from_settings(settings)
        self._owns_http = http_client is None
        self._http = http_client if http_client is not None else httpx.Client()
        self._sleep = sleep
        self._jitter = jitter
        self._clock = clock

    def __repr__(self) -> str:
        return f"HttpGitHubClient(base_url={self._base_url!r})"

    def close(self) -> None:
        """Close the underlying HTTP client if this object created it."""
        if self._owns_http:
            self._http.close()

    # ------------------------------------------------------------------ GitHubClient protocol

    def get_workflow_run(self, repository: RepositoryRef, run_id: int) -> WorkflowRun:
        """Return one workflow run. See ``GitHubClient.get_workflow_run``."""
        prefix = self._repo_path(repository)
        rid = self._positive_int(run_id, "run_id")
        reply = self._get(
            f"{prefix}/actions/runs/{rid}",
            repository=repository,
            resource="run",
            subject=f"workflow run {rid}",
        )
        return self._map_run(self._json(reply, "workflow run"), repository)

    def list_workflow_runs(
        self, repository: RepositoryRef, *, conclusion: str | None = "failure", limit: int = 20
    ) -> tuple[WorkflowRun, ...]:
        """List recent runs, newest first, at most ``limit`` (and ``github_max_runs``)."""
        prefix = self._repo_path(repository)
        cap = min(limit, self._settings.github_max_runs)
        if cap < 1:
            return ()
        params: dict[str, str | int] = {"per_page": cap}
        if conclusion is not None:
            params["status"] = conclusion
        reply = self._get(
            f"{prefix}/actions/runs",
            params=params,
            repository=repository,
            resource="repository",
            subject=repository.full_name,
        )
        data = self._json(reply, "workflow runs")
        items = data.get("workflow_runs")
        if not isinstance(items, list):
            msg = "GitHub returned an unexpected workflow runs response"
            raise GitHubUpstreamError(msg)
        return tuple(self._map_run(item, repository) for item in items[:cap])

    def list_jobs(self, repository: RepositoryRef, run_id: int) -> tuple[WorkflowJob, ...]:
        """Return every job of a run (all pages, up to 1000 jobs)."""
        prefix = self._repo_path(repository)
        rid = self._positive_int(run_id, "run_id")
        jobs: list[WorkflowJob] = []
        for page in range(1, _MAX_JOB_PAGES + 1):
            reply = self._get(
                f"{prefix}/actions/runs/{rid}/jobs",
                params={"per_page": _JOBS_PER_PAGE, "page": page, "filter": "all"},
                repository=repository,
                resource="run",
                subject=f"workflow run {rid}",
            )
            data = self._json(reply, "jobs")
            items = data.get("jobs")
            if not isinstance(items, list):
                msg = "GitHub returned an unexpected jobs response"
                raise GitHubUpstreamError(msg)
            jobs.extend(self._map_job(item, rid) for item in items)
            if len(items) < _JOBS_PER_PAGE:
                break
        return tuple(jobs)

    def download_job_log(self, repository: RepositoryRef, job_id: int) -> bytes:
        """Return the raw log bytes of one job, unmodified.

        At most ``max_log_bytes + 1`` bytes are returned. A result longer than ``max_log_bytes``
        means the log is over the limit (see the module docstring).
        """
        prefix = self._repo_path(repository)
        jid = self._positive_int(job_id, "job_id")
        reply = self._get(
            f"{prefix}/actions/jobs/{jid}/logs",
            repository=repository,
            resource="log",
            subject=f"job {jid}",
            max_bytes=self._settings.max_log_bytes + 1,
            follow_redirects=True,
            enforce_deadline=False,
        )
        return reply.body

    def download_repository_archive(
        self, repository: RepositoryRef, ref: str, *, max_bytes: int
    ) -> bytes:
        """Return the gzip tarball of the repository at ``ref``, unmodified.

        GET ``/repos/{owner}/{repo}/tarball/{ref}``. GitHub redirects to ``codeload.github.com``
        and the redirect is followed by hand, with the same rules as for logs (HTTPS only, no
        ``Authorization`` header to another origin). The body is streamed and stops after
        ``max_bytes + 1`` bytes: a longer result means the archive is over the limit. Redirects
        may only go to ``codeload.github.com`` or the API origin. The whole download (hops,
        retries and backoff included) must finish within ``archive_download_timeout_s``, or
        ``GitHubTimeoutError`` is raised.
        """
        prefix = self._repo_path(repository)
        if not _REF_RE.fullmatch(ref) or ref in {".", ".."} or ref.startswith("-"):
            msg = "invalid ref"
            raise ValueError(msg)
        limit = self._positive_int(max_bytes, "max_bytes")
        reply = self._get(
            f"{prefix}/tarball/{ref}",
            repository=repository,
            resource="archive",
            subject=f"{repository.full_name} at {ref}",
            max_bytes=limit + 1,
            follow_redirects=True,
            enforce_deadline=False,
            redirect_hosts=_ARCHIVE_REDIRECT_HOSTS,
            total_deadline_s=self._settings.archive_download_timeout_s,
        )
        return reply.body

    # ------------------------------------------------------------------ request path

    def _get(
        self,
        path: str,
        *,
        repository: RepositoryRef,
        resource: Resource,
        subject: str,
        params: Mapping[str, str | int] | None = None,
        max_bytes: int = _MAX_JSON_BYTES,
        follow_redirects: bool = False,
        probe: bool = True,
        enforce_deadline: bool = True,
        redirect_hosts: frozenset[str] | None = None,
        total_deadline_s: float | None = None,
    ) -> _Reply:
        """Issue one logical GET (the only request path) and return a successful reply.

        Raises the typed errors documented on the protocol for any other outcome.
        """
        url = httpx.URL(self._base_url + path)
        token = self._token()
        origin = _origin(url)
        hard_stop = None if total_deadline_s is None else self._clock() + total_deadline_s
        redirected = False
        for _hop in range(_MAX_REDIRECTS + 1):
            send_auth = _origin(url) == origin
            reply = self._send_with_retries(
                url,
                params=None if redirected else params,
                token=token if send_auth else None,
                max_bytes=max_bytes,
                redirected=redirected,
                enforce_deadline=enforce_deadline,
                hard_stop=hard_stop,
            )
            if follow_redirects and reply.status in _REDIRECT_STATUSES:
                location = reply.headers.get("location")
                if not location:
                    msg = "GitHub sent a redirect without a location"
                    raise GitHubUpstreamError(msg)
                target = httpx.URL(urljoin(str(url), location))
                if target.scheme != "https":
                    msg = "GitHub redirected to a non-HTTPS location"
                    raise GitHubUpstreamError(msg)
                if redirect_hosts is not None and not _redirect_allowed(
                    target, redirect_hosts, origin
                ):
                    msg = "GitHub redirected to a host that is not allowed"
                    raise GitHubUpstreamError(msg)
                url = target
                redirected = True
                continue
            if 300 <= reply.status < 400:
                raise map_unfollowed_redirect(
                    reply.status, reply.headers.get("location"), self._redactor
                )
            if reply.status < 400:
                return reply
            if reply.status == 404 and resource != "repository" and probe and not redirected:
                self._raise_if_repository_inaccessible(repository)
            raise map_error_response(
                reply.status,
                reply.headers,
                reply.body,
                resource=resource,
                subject=subject,
                redactor=self._redactor,
                redirected=redirected,
            )
        msg = "GitHub redirected too many times"
        raise GitHubUpstreamError(msg)

    def _raise_if_repository_inaccessible(self, repository: RepositoryRef) -> None:
        """GitHub answers 404 for a missing run and for an unreadable repository alike.

        On a run, job or log 404, one extra GET of the repository tells them apart. Any other
        outcome of the probe leaves the caller to report the original 404.
        """
        try:
            self._get(
                self._repo_path(repository),
                repository=repository,
                resource="repository",
                subject=repository.full_name,
                probe=False,
            )
        except RepositoryNotAccessibleError:
            raise
        except BuildSageError:  # best effort: the original 404 stands
            logger.debug("repository probe failed", extra={"repository": repository.full_name})

    def _send_with_retries(
        self,
        url: httpx.URL,
        *,
        params: Mapping[str, str | int] | None,
        token: str | None,
        max_bytes: int,
        redirected: bool,
        enforce_deadline: bool,
        hard_stop: float | None,
    ) -> _Reply:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": _API_VERSION,
            "User-Agent": "buildsage/0.1 (read-only)",
        }
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        max_attempts = self._settings.github_max_retries + 1
        for attempt in range(max_attempts):
            last = attempt == max_attempts - 1
            self._check_hard_stop(hard_stop)
            # The handlers only record the failure. Raising happens outside them so that no
            # httpx exception (whose message may embed request details) is chained to what the
            # caller sees, through either ``__cause__`` or ``__context__``.
            failure: tuple[str, str] | None = None
            reply: _Reply | None = None
            try:
                reply = self._send_once(
                    url, params, headers, max_bytes, redirected, enforce_deadline, hard_stop
                )
            except httpx.TimeoutException as exc:
                failure = ("timeout", type(exc).__name__)
            except httpx.TransportError as exc:
                failure = ("transport", type(exc).__name__)
            except httpx.HTTPError as exc:
                failure = ("http", type(exc).__name__)
            if failure is not None:
                kind, name = failure
                if kind == "http":
                    msg = f"GitHub request failed ({name})"
                    raise GitHubUpstreamError(msg) from None
                self._check_hard_stop(hard_stop)
                if last:
                    if kind == "timeout":
                        msg = f"GitHub request timed out after {max_attempts} attempt(s)"
                        raise GitHubTimeoutError(msg) from None
                    msg = f"Could not reach GitHub after {max_attempts} attempt(s) ({name})"
                    raise GitHubUpstreamError(msg) from None
                self._backoff(attempt, "timeout" if kind == "timeout" else name)
                continue
            assert reply is not None  # noqa: S101 - set whenever no failure was recorded
            if reply.status in TRANSIENT_STATUSES and not last:
                self._check_hard_stop(hard_stop)
                self._backoff(attempt, f"http {reply.status}")
                continue
            return reply
        msg = "unreachable"  # pragma: no cover
        raise GitHubUpstreamError(msg)  # pragma: no cover

    def _send_once(
        self,
        url: httpx.URL,
        params: Mapping[str, str | int] | None,
        headers: dict[str, str],
        max_bytes: int,
        redirected: bool,
        enforce_deadline: bool,
        hard_stop: float | None,
    ) -> _Reply:
        started = self._clock()
        deadline = self._settings.github_timeout_s
        timeout = httpx.Timeout(self._settings.github_timeout_s)
        logger.debug("GET %s", url.copy_with(query=None, fragment=None))
        with self._http.stream(
            "GET",
            url,
            params=dict(params) if params else None,
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
        ) as response:
            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_bytes():
                chunks.append(chunk)
                size += len(chunk)
                now = self._clock()
                if enforce_deadline and now - started > deadline:
                    msg = "GitHub response exceeded the per-attempt deadline"
                    raise _DeadlineExceededError(msg)
                if hard_stop is not None and now >= hard_stop:
                    msg = "GitHub response exceeded the overall download deadline"
                    raise _DeadlineExceededError(msg)
                if size > max_bytes:
                    break
            body = b"".join(chunks)
            overflow = len(body) > max_bytes
            if overflow:
                body = body[:max_bytes]
            return _Reply(response.status_code, response.headers, body, overflow, redirected)

    def _check_hard_stop(self, hard_stop: float | None) -> None:
        if hard_stop is not None and self._clock() >= hard_stop:
            msg = "GitHub download exceeded its overall time limit"
            raise GitHubTimeoutError(msg)

    def _backoff(self, attempt: int, reason: str) -> None:
        s = self._settings
        ceiling = min(s.retry_backoff_max_s, s.retry_backoff_base_s * (2**attempt))
        delay = ceiling * (0.5 + 0.5 * self._jitter())
        logger.warning(
            "transient GitHub failure (%s), retry %d in %.2fs", reason, attempt + 1, delay
        )
        self._sleep(delay)

    # ------------------------------------------------------------------ helpers

    def _token(self) -> str:
        token = self._settings.github_token
        if token is None:
            msg = "GITHUB_TOKEN is not set. Configure a read-only GitHub token in the environment."
            raise GitHubConfigError(msg)
        return token.get_secret_value()

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            msg = f"{name} must be a positive integer"
            raise ValueError(msg)
        return value

    @staticmethod
    def _repo_path(repository: RepositoryRef) -> str:
        owner, name = repository.owner, repository.name
        if not _OWNER_RE.fullmatch(owner) or not _NAME_RE.fullmatch(name):
            msg = "invalid repository identifier"
            raise RepositoryNotAccessibleError(msg)
        if name in {".", ".."} or owner.startswith("-"):
            msg = f"Repository {owner}/{name} does not exist or is not accessible"
            raise RepositoryNotAccessibleError(msg)
        return f"/repos/{owner}/{name}"

    def _json(self, reply: _Reply, what: str) -> dict[str, Any]:
        if reply.overflow:
            msg = f"GitHub {what} response is too large"
            raise GitHubUpstreamError(msg)
        try:
            data = json.loads(reply.body)
        except ValueError as exc:
            msg = f"GitHub returned invalid JSON for {what}"
            raise GitHubUpstreamError(msg) from exc
        if not isinstance(data, dict):
            msg = f"GitHub returned an unexpected {what} response"
            raise GitHubUpstreamError(msg)
        return data

    @staticmethod
    def _dt(value: Any) -> datetime | None:
        if value is None:
            return None
        return datetime.fromisoformat(str(value))

    def _map_run(self, item: Any, repository: RepositoryRef) -> WorkflowRun:
        try:
            created = self._dt(item["created_at"])
            updated = self._dt(item["updated_at"])
            if created is None or updated is None:
                msg = "missing timestamps"
                raise ValueError(msg)
            return WorkflowRun(
                run_id=item["id"],
                repository=repository,
                workflow_name=item.get("name") or "",
                branch=item.get("head_branch"),
                head_sha=item["head_sha"],
                event=item["event"],
                status=item["status"],
                conclusion=item.get("conclusion"),
                created_at=created,
                updated_at=updated,
                html_url=item["html_url"],
                run_attempt=item.get("run_attempt") or 1,
            )
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            msg = "GitHub returned a workflow run in an unexpected format"
            raise GitHubUpstreamError(msg) from exc

    def _map_job(self, item: Any, run_id: int) -> WorkflowJob:
        try:
            steps = tuple(
                JobStep(
                    name=s["name"],
                    number=s["number"],
                    status=s["status"],
                    conclusion=s.get("conclusion"),
                )
                for s in (item.get("steps") or [])
            )
            return WorkflowJob(
                job_id=item["id"],
                run_id=item.get("run_id") or run_id,
                name=item["name"],
                status=item["status"],
                conclusion=item.get("conclusion"),
                started_at=self._dt(item.get("started_at")),
                completed_at=self._dt(item.get("completed_at")),
                steps=steps,
                html_url=item["html_url"],
            )
        except (KeyError, TypeError, ValueError, AttributeError, ValidationError) as exc:
            msg = "GitHub returned a job in an unexpected format"
            raise GitHubUpstreamError(msg) from exc


__all__ = ["HttpGitHubClient"]
