"""Unit tests for the read-only GitHub client, using ``httpx.MockTransport`` only."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, datetime

import httpx
import pytest

from buildsage.common.errors import (
    BuildSageError,
    GitHubConfigError,
    GitHubTimeoutError,
    GitHubUpstreamError,
    NotFoundError,
    RateLimitedError,
    RepositoryNotAccessibleError,
)
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import GitHubClient
from buildsage.pipeline.github.client import HttpGitHubClient

TOKEN = "ghp_" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4zQ7Bc"
REPO = RepositoryRef.parse("octo/demo")
RUN_URL = "https://api.github.com/repos/octo/demo/actions/runs/42"
SHA = "a" * 40

RUN_JSON = {
    "id": 42,
    "name": "CI",
    "head_branch": "main",
    "head_sha": SHA,
    "event": "push",
    "status": "completed",
    "conclusion": "failure",
    "created_at": "2024-05-01T10:00:00Z",
    "updated_at": "2024-05-01T10:05:00Z",
    "html_url": "https://github.com/octo/demo/actions/runs/42",
    "run_attempt": 2,
}
JOB_JSON = {
    "id": 7,
    "run_id": 42,
    "name": "build",
    "status": "completed",
    "conclusion": "failure",
    "started_at": "2024-05-01T10:00:10Z",
    "completed_at": "2024-05-01T10:04:00Z",
    "html_url": "https://github.com/octo/demo/actions/runs/42/job/7",
    "steps": [
        {"name": "Set up job", "number": 1, "status": "completed", "conclusion": "success"},
        {"name": "mvn test", "number": 2, "status": "completed", "conclusion": "failure"},
    ],
}

Handler = Callable[[httpx.Request], httpx.Response]


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "github_token": TOKEN,
        "github_max_retries": 2,
        "github_timeout_s": 5.0,
    }
    values.update(overrides)
    return load_settings(env_file=None, **values)


class Harness:
    def __init__(
        self,
        handler: Handler,
        *,
        clock: Callable[[], float] | None = None,
        **overrides: object,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []

        def recording(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return handler(request)

        http = httpx.Client(transport=httpx.MockTransport(recording))
        self.client = HttpGitHubClient(
            make_settings(**overrides),
            http_client=http,
            sleep=self.sleeps.append,
            jitter=lambda: 1.0,
            **({"clock": clock} if clock is not None else {}),
        )


def respond(status: int, payload: object | None = None, **headers: str) -> httpx.Response:
    if isinstance(payload, bytes):
        return httpx.Response(status, content=payload, headers=headers)
    return httpx.Response(status, json=payload, headers=headers)


def test_satisfies_protocol() -> None:
    assert isinstance(Harness(lambda r: respond(200, {})).client, GitHubClient)


def test_get_workflow_run_maps_json_and_sends_bearer_token() -> None:
    h = Harness(lambda r: respond(200, RUN_JSON))
    run = h.client.get_workflow_run(REPO, 42)
    assert run.run_id == 42
    assert run.workflow_name == "CI"
    assert run.branch == "main"
    assert run.conclusion == "failure"
    assert run.run_attempt == 2
    assert run.created_at == datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
    request = h.requests[0]
    assert request.method == "GET"
    assert str(request.url) == RUN_URL
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"


def test_every_request_is_get() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/jobs"):
            return respond(200, {"jobs": [JOB_JSON]})
        if request.url.path.endswith("/logs"):
            return respond(200, b"log")
        if request.url.path.endswith("/runs"):
            return respond(200, {"workflow_runs": [RUN_JSON]})
        return respond(200, RUN_JSON)

    h = Harness(handler)
    h.client.get_workflow_run(REPO, 42)
    h.client.list_workflow_runs(REPO)
    h.client.list_jobs(REPO, 42)
    h.client.download_job_log(REPO, 7)
    assert {r.method for r in h.requests} == {"GET"}


def test_client_has_no_non_get_methods() -> None:
    forbidden = ("post", "put", "patch", "delete", "head", "options", "request")
    names = [n.lstrip("_").lower() for n in dir(HttpGitHubClient)]
    assert not [n for n in names if n.startswith(forbidden)]


def test_list_workflow_runs_params_and_cap() -> None:
    runs = [{**RUN_JSON, "id": i} for i in range(1, 8)]
    h = Harness(lambda r: respond(200, {"workflow_runs": runs}), github_max_runs=5)
    result = h.client.list_workflow_runs(REPO, conclusion="failure", limit=50)
    assert len(result) == 5
    params = h.requests[0].url.params
    assert params["status"] == "failure"
    assert params["per_page"] == "5"


def test_list_workflow_runs_without_conclusion_and_empty() -> None:
    h = Harness(lambda r: respond(200, {"workflow_runs": []}))
    assert h.client.list_workflow_runs(REPO, conclusion=None, limit=3) == ()
    assert "status" not in h.requests[0].url.params
    assert h.client.list_workflow_runs(REPO, limit=0) == ()
    assert len(h.requests) == 1


def test_list_jobs_maps_steps_and_paginates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        if page == 1:
            return respond(200, {"jobs": [{**JOB_JSON, "id": i} for i in range(1, 101)]})
        return respond(200, {"jobs": [JOB_JSON]})

    h = Harness(handler)
    jobs = h.client.list_jobs(REPO, 42)
    assert len(jobs) == 101
    assert jobs[-1].is_failure
    assert [s.name for s in jobs[-1].steps] == ["Set up job", "mvn test"]
    assert jobs[-1].steps[1].conclusion == "failure"


def test_download_job_log_returns_raw_bytes() -> None:
    raw = b"\x1b[31mline\r\n\xff\xfe binary\n"
    h = Harness(lambda r: respond(200, raw))
    assert h.client.download_job_log(REPO, 7) == raw
    assert h.requests[0].url.path == "/repos/octo/demo/actions/jobs/7/logs"


def test_download_job_log_is_bounded_by_max_log_bytes() -> None:
    h = Harness(lambda r: respond(200, b"x" * 5000), max_log_bytes=1000)
    assert len(h.client.download_job_log(REPO, 7)) == 1001


# ---------------------------------------------------------------------- error mapping


def _repo_aware(run_status: int, repo_status: int) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/octo/demo":
            return respond(repo_status, {"message": "Not Found"})
        return respond(run_status, {"message": "Not Found"})

    return handler


@pytest.mark.parametrize("status", [404, 403])
def test_repository_error_on_list(status: int) -> None:
    h = Harness(lambda r: respond(status, {"message": "nope"}))
    with pytest.raises(RepositoryNotAccessibleError) as info:
        h.client.list_workflow_runs(REPO)
    assert "does not exist or is not accessible with the configured credentials" in str(info.value)
    assert len(h.requests) == 1


def test_run_404_with_readable_repository_is_not_found() -> None:
    h = Harness(_repo_aware(404, 200))
    with pytest.raises(NotFoundError):
        h.client.get_workflow_run(REPO, 42)
    with pytest.raises(NotFoundError):
        h.client.list_jobs(REPO, 42)


def test_run_404_with_unreadable_repository_is_repository_error() -> None:
    h = Harness(_repo_aware(404, 404))
    with pytest.raises(RepositoryNotAccessibleError):
        h.client.get_workflow_run(REPO, 42)


def test_403_on_run_is_repository_error() -> None:
    h = Harness(lambda r: respond(403, {"message": "Resource not accessible"}))
    with pytest.raises(RepositoryNotAccessibleError):
        h.client.get_workflow_run(REPO, 42)


@pytest.mark.parametrize("status", [403, 429])
def test_rate_limited_with_reset(status: int) -> None:
    h = Harness(
        lambda r: respond(
            status,
            {"message": "API rate limit exceeded"},
            **{"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1700000000"},
        )
    )
    with pytest.raises(RateLimitedError) as info:
        h.client.get_workflow_run(REPO, 42)
    assert info.value.reset_at == datetime.fromtimestamp(1700000000, tz=UTC)
    assert info.value.retryable
    assert len(h.requests) == 1
    assert h.sleeps == []


def test_429_without_headers_is_rate_limited() -> None:
    h = Harness(lambda r: respond(429, {"message": "slow down"}))
    with pytest.raises(RateLimitedError) as info:
        h.client.get_workflow_run(REPO, 42)
    assert info.value.reset_at is None


def test_410_log_is_expired() -> None:
    h = Harness(lambda r: respond(410, {"message": "Gone"}))
    with pytest.raises(NotFoundError) as info:
        h.client.download_job_log(REPO, 7)
    assert info.value.details["reason"] == "expired"


def test_missing_log_is_unavailable() -> None:
    h = Harness(_repo_aware(404, 200))
    with pytest.raises(NotFoundError) as info:
        h.client.download_job_log(REPO, 7)
    assert info.value.details["reason"] == "unavailable"


def test_other_4xx_is_not_retried() -> None:
    h = Harness(lambda r: respond(422, {"message": "bad"}))
    with pytest.raises(GitHubUpstreamError):
        h.client.get_workflow_run(REPO, 42)
    assert len(h.requests) == 1
    assert h.sleeps == []


def test_5xx_retry_then_success_with_backoff() -> None:
    answers = iter([503, 502, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(answers)
        return respond(status, RUN_JSON if status == 200 else {"message": "boom"})

    h = Harness(handler, retry_backoff_base_s=0.5, retry_backoff_max_s=8.0)
    assert h.client.get_workflow_run(REPO, 42).run_id == 42
    assert len(h.requests) == 3
    assert h.sleeps == [0.5, 1.0]  # jitter fixed at 1.0 -> full ceiling, doubling


def test_backoff_is_capped_and_jittered() -> None:
    h = Harness(
        lambda r: respond(503, {}),
        github_max_retries=4,
        retry_backoff_base_s=1.0,
        retry_backoff_max_s=3.0,
    )
    h.client._jitter = lambda: 0.0
    with pytest.raises(GitHubUpstreamError):
        h.client.get_workflow_run(REPO, 42)
    assert h.sleeps == [0.5, 1.0, 1.5, 1.5]


def test_5xx_exhausted_raises_upstream() -> None:
    h = Harness(lambda r: respond(504, {"message": "gateway"}))
    with pytest.raises(GitHubUpstreamError):
        h.client.get_workflow_run(REPO, 42)
    assert len(h.requests) == 3  # 1 + github_max_retries
    assert len(h.sleeps) == 2


def test_500_is_not_retried() -> None:
    h = Harness(lambda r: respond(500, {"message": "oops"}))
    with pytest.raises(GitHubUpstreamError):
        h.client.get_workflow_run(REPO, 42)
    assert len(h.requests) == 1


def test_timeout_is_retried_then_raises_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    h = Harness(handler)
    with pytest.raises(GitHubTimeoutError):
        h.client.get_workflow_run(REPO, 42)
    assert len(h.requests) == 3


def test_timeout_then_success() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectTimeout("slow", request=request)
        return respond(200, RUN_JSON)

    h = Harness(handler)
    assert h.client.get_workflow_run(REPO, 42).run_id == 42


def test_connection_error_retried_then_upstream_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    h = Harness(handler)
    with pytest.raises(GitHubUpstreamError):
        h.client.get_workflow_run(REPO, 42)
    assert len(h.requests) == 3


def test_every_request_carries_the_configured_timeout() -> None:
    h = Harness(lambda r: respond(200, RUN_JSON), github_timeout_s=7.0)
    h.client.get_workflow_run(REPO, 42)
    assert h.requests[0].extensions["timeout"]["read"] == 7.0


def test_malformed_json_is_upstream_error() -> None:
    h = Harness(lambda r: respond(200, b"not json"))
    with pytest.raises(GitHubUpstreamError):
        h.client.get_workflow_run(REPO, 42)
    h = Harness(lambda r: respond(200, {"id": 1}))
    with pytest.raises(GitHubUpstreamError):
        h.client.get_workflow_run(REPO, 42)


def test_missing_token_raises_config_error_naming_variable() -> None:
    settings = load_settings(env_file=None)
    assert settings.github_token is None
    called: list[httpx.Request] = []
    http = httpx.Client(transport=httpx.MockTransport(lambda r: called.append(r) or respond(200)))
    client = HttpGitHubClient(settings, http_client=http)
    with pytest.raises(GitHubConfigError) as info:
        client.get_workflow_run(REPO, 42)
    assert "GITHUB_TOKEN" in str(info.value)
    assert called == []


def test_invalid_ids_make_no_request() -> None:
    h = Harness(lambda r: respond(200, RUN_JSON))
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            h.client.get_workflow_run(REPO, bad)
    traversal = RepositoryRef.model_construct(owner="octo", name="..", full_name="octo/..")
    with pytest.raises(RepositoryNotAccessibleError):
        h.client.get_workflow_run(traversal, 1)
    assert h.requests == []


# ---------------------------------------------------------------------- secrecy


def test_token_never_appears_in_errors_repr_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    leak = {"message": f"Bad credentials for {TOKEN} Authorization: Bearer {TOKEN}"}
    scenarios: list[Handler] = [
        lambda r: respond(404, leak),
        lambda r: respond(403, leak),
        lambda r: respond(429, leak),
        lambda r: respond(500, leak),
        lambda r: respond(503, leak),
        lambda r: respond(422, leak),
        lambda r: respond(410, leak),
    ]
    collected: list[str] = []
    for handler in scenarios:
        h = Harness(handler)
        collected.append(repr(h.client))
        for call in (
            lambda c=h.client: c.get_workflow_run(REPO, 42),
            lambda c=h.client: c.list_workflow_runs(REPO),
            lambda c=h.client: c.list_jobs(REPO, 42),
            lambda c=h.client: c.download_job_log(REPO, 7),
        ):
            with pytest.raises(BuildSageError) as info:
                call()
            exc = info.value
            collected.extend(
                [str(exc), repr(exc), exc.message, repr(exc.details), repr(exc.to_error_info())]
            )

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect {TOKEN}", request=request)

    with pytest.raises(GitHubUpstreamError) as info:
        Harness(boom).client.get_workflow_run(REPO, 42)
    collected.extend([str(info.value), repr(info.value)])

    assert collected
    for text in collected:
        assert TOKEN not in text
    for record in caplog.records:
        assert TOKEN not in record.getMessage()
        assert TOKEN not in repr(record.__dict__)


def test_error_message_includes_only_a_short_snippet() -> None:
    h = Harness(lambda r: respond(422, {"message": "x" * 5000}))
    with pytest.raises(GitHubUpstreamError) as info:
        h.client.get_workflow_run(REPO, 42)
    assert len(str(info.value)) < 400


# ---------------------------------------------------------------------- redirects


def test_cross_origin_redirect_does_not_forward_authorization() -> None:
    storage = "https://pipelines.blob.example.net/logs/7?sig=abc"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"Location": storage})
        return respond(200, b"the log")

    h = Harness(handler)
    assert h.client.download_job_log(REPO, 7) == b"the log"
    assert len(h.requests) == 2
    assert h.requests[0].headers["Authorization"] == f"Bearer {TOKEN}"
    assert h.requests[1].url.host == "pipelines.blob.example.net"
    assert "Authorization" not in h.requests[1].headers
    assert h.requests[1].url.query == b"sig=abc"


def test_same_origin_redirect_keeps_authorization() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/logs"):
            return httpx.Response(302, headers={"Location": "/elsewhere/7"})
        return respond(200, b"ok")

    h = Harness(handler)
    assert h.client.download_job_log(REPO, 7) == b"ok"
    assert h.requests[1].headers["Authorization"] == f"Bearer {TOKEN}"


def test_redirect_to_http_is_refused() -> None:
    h = Harness(lambda r: httpx.Response(302, headers={"Location": "http://evil.example/x"}))
    with pytest.raises(GitHubUpstreamError):
        h.client.download_job_log(REPO, 7)
    assert len(h.requests) == 1


def test_redirect_loop_is_bounded() -> None:
    h = Harness(lambda r: httpx.Response(302, headers={"Location": "https://a.example/x"}))
    with pytest.raises(GitHubUpstreamError):
        h.client.download_job_log(REPO, 7)
    assert len(h.requests) == 4


def test_expired_signed_url_maps_to_not_found_expired_or_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"Location": "https://blob.example.net/x"})
        return respond(403, b"<Error>Signature expired</Error>")

    h = Harness(handler)
    with pytest.raises(NotFoundError) as info:
        h.client.download_job_log(REPO, 7)
    assert info.value.details["reason"] == "unavailable"
    assert len(h.requests) == 2


# ---------------------------------------------------------------------- unfollowed 3xx (R4)


def _calls(h: Harness) -> list[Callable[[], object]]:
    return [
        lambda: h.client.get_workflow_run(REPO, 42),
        lambda: h.client.list_workflow_runs(REPO),
        lambda: h.client.list_jobs(REPO, 42),
    ]


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_moved_repository_redirect_is_repository_error(status: int) -> None:
    location = f"https://api.github.com/repositories/123/actions/runs/42?access_token={TOKEN}"
    h = Harness(lambda r: httpx.Response(status, headers={"Location": location}))
    for call in _calls(h):
        with pytest.raises(RepositoryNotAccessibleError) as info:
            call()
        text = str(info.value) + repr(info.value.details)
        assert "moved or renamed" in text
        assert "owner/name" in text
        assert TOKEN not in text
        assert "access_token" not in text
        assert len(text) < 500
    assert len(h.requests) == 3  # no retry, no repository probe, no redirect following


@pytest.mark.parametrize("status", [303, 304])
def test_other_3xx_is_upstream_error(status: int) -> None:
    h = Harness(lambda r: httpx.Response(status, headers={"Location": "/x"}))
    for call in _calls(h):
        with pytest.raises(GitHubUpstreamError) as info:
            call()
        assert "unexpected format" not in str(info.value)
        assert str(status) in str(info.value)


def test_redirect_without_location_is_still_repository_error() -> None:
    h = Harness(lambda r: httpx.Response(301))
    with pytest.raises(RepositoryNotAccessibleError):
        h.client.get_workflow_run(REPO, 42)


# ---------------------------------------------------------------------- 401 (R5)


@pytest.mark.parametrize("path_kind", ["run", "runs", "jobs", "log"])
def test_401_is_config_error_not_retried_no_probe(path_kind: str) -> None:
    h = Harness(lambda r: respond(401, {"message": f"Bad credentials {TOKEN}"}))
    calls: dict[str, Callable[[], object]] = {
        "run": lambda: h.client.get_workflow_run(REPO, 42),
        "runs": lambda: h.client.list_workflow_runs(REPO),
        "jobs": lambda: h.client.list_jobs(REPO, 42),
        "log": lambda: h.client.download_job_log(REPO, 7),
    }
    with pytest.raises(GitHubConfigError) as info:
        calls[path_kind]()
    text = str(info.value) + repr(info.value.details)
    assert "GITHUB_TOKEN" in text
    assert "rejected" in text
    assert TOKEN not in text
    assert len(h.requests) == 1
    assert h.sleeps == []


# ---------------------------------------------------------------------- exception chain (T1)


def _chain_texts(exc: BaseException | None) -> list[str]:
    seen: set[int] = set()
    texts: list[str] = []
    stack = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        texts.extend([str(current), repr(current), repr(current.args)])
        stack.extend([current.__cause__, current.__context__])
    return texts


@pytest.mark.parametrize(
    "make_exc",
    [
        lambda m, r: httpx.ConnectError(m, request=r),
        lambda m, r: httpx.ReadTimeout(m, request=r),
        lambda m, r: httpx.DecodingError(m, request=r),
    ],
)
def test_token_not_in_exception_chain_of_transport_errors(
    make_exc: Callable[[str, httpx.Request], httpx.HTTPError],
) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise make_exc(f"failure with {TOKEN}", request)

    with pytest.raises(BuildSageError) as info:
        Harness(boom).client.get_workflow_run(REPO, 42)
    for text in _chain_texts(info.value):
        assert TOKEN not in text


class _FakeClock:
    """Monotonic clock that only moves when a test advances it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _DripStream(httpx.SyncByteStream):
    """Yields chunks and advances the fake clock before each one (no real waiting)."""

    def __init__(self, clock: _FakeClock, chunks: list[bytes], step: float) -> None:
        self._clock = clock
        self._chunks = chunks
        self._step = step

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._chunks:
            self._clock.now += self._step
            yield chunk


def _drip_response(clock: _FakeClock, body: bytes, step: float) -> httpx.Response:
    chunks = [body[i : i + 1] for i in range(len(body))]
    return httpx.Response(200, stream=_DripStream(clock, chunks, step))


def test_slow_drip_json_aborts_with_timeout_and_is_retried_within_limit() -> None:
    clock = _FakeClock()
    body = json.dumps(RUN_JSON).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        clock.now = 0.0
        return _drip_response(clock, body, step=1.0)  # deadline is 5s, body has many bytes

    h = Harness(handler, clock=clock)
    with pytest.raises(GitHubTimeoutError) as info:
        h.client.get_workflow_run(REPO, 42)
    assert len(h.requests) == 3  # 1 + github_max_retries (2), then gives up
    assert len(h.sleeps) == 2
    for text in _chain_texts(info.value):
        assert TOKEN not in text


def test_slow_drip_then_fast_response_succeeds_on_retry() -> None:
    clock = _FakeClock()
    body = json.dumps(RUN_JSON).encode()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        clock.now = 0.0
        if calls == 1:
            return _drip_response(clock, body, step=1.0)
        return _drip_response(clock, body, step=0.0)

    h = Harness(handler, clock=clock)
    assert h.client.get_workflow_run(REPO, 42).run_id == 42
    assert len(h.requests) == 2


def test_fast_response_within_deadline_is_unaffected() -> None:
    clock = _FakeClock()
    body = json.dumps(RUN_JSON).encode()
    h = Harness(lambda r: _drip_response(clock, body, step=0.01), clock=clock)
    assert h.client.get_workflow_run(REPO, 42).run_id == 42
    assert len(h.requests) == 1


def test_log_download_is_not_subject_to_the_json_deadline() -> None:
    clock = _FakeClock()
    body = b"line one\nline two\n"
    h = Harness(lambda r: _drip_response(clock, body, step=1.0), clock=clock)
    assert h.client.download_job_log(REPO, 7) == body
    assert clock.now > 5.0  # far beyond github_timeout_s, and still accepted
    assert len(h.requests) == 1


# ---------------------------------------------------------------------- repository archive
def test_download_repository_archive_follows_redirect_without_leaking_the_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(
                302, headers={"Location": "https://codeload.github.com/octo/demo/legacy.tar.gz/x"}
            )
        return respond(200, b"tarball-bytes")

    h = Harness(handler)
    assert h.client.download_repository_archive(REPO, SHA, max_bytes=1000) == b"tarball-bytes"
    assert h.requests[0].method == "GET"
    assert h.requests[0].url.path == f"/repos/octo/demo/tarball/{SHA}"
    assert h.requests[0].headers["Authorization"] == f"Bearer {TOKEN}"
    assert h.requests[1].url.host == "codeload.github.com"
    assert "Authorization" not in h.requests[1].headers


def test_download_repository_archive_is_bounded() -> None:
    h = Harness(lambda r: respond(200, b"x" * 5000))
    assert len(h.client.download_repository_archive(REPO, SHA, max_bytes=1000)) == 1001


def test_download_repository_archive_rejects_bad_input_without_a_request() -> None:
    h = Harness(lambda r: respond(200, b"x"))
    for ref in ("", "..", "a/b", "-x", "a b", "x?y=1", "a" * 101):
        with pytest.raises(ValueError, match="ref"):
            h.client.download_repository_archive(REPO, ref, max_bytes=10)
    with pytest.raises(ValueError, match="max_bytes"):
        h.client.download_repository_archive(REPO, SHA, max_bytes=0)
    assert h.requests == []


def test_download_repository_archive_missing_ref_is_not_found() -> None:
    h = Harness(_repo_aware(404, 200))
    with pytest.raises(NotFoundError) as info:
        h.client.download_repository_archive(REPO, SHA, max_bytes=10)
    assert info.value.details["reason"] == "unavailable"


def test_download_repository_archive_inaccessible_repository() -> None:
    h = Harness(_repo_aware(404, 404))
    with pytest.raises(RepositoryNotAccessibleError):
        h.client.download_repository_archive(REPO, SHA, max_bytes=10)


def test_download_repository_archive_expired_storage_link() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"Location": "https://codeload.github.com/x"})
        return respond(410, b"gone")

    h = Harness(handler)
    with pytest.raises(NotFoundError, match="archive") as info:
        h.client.download_repository_archive(REPO, SHA, max_bytes=10)
    assert info.value.details["reason"] == "expired"


def test_download_repository_archive_rate_limit_and_missing_token() -> None:
    h = Harness(lambda r: respond(403, {"message": "limit"}, **{"X-RateLimit-Remaining": "0"}))
    with pytest.raises(RateLimitedError):
        h.client.download_repository_archive(REPO, SHA, max_bytes=10)
    no_token = Harness(lambda r: respond(200, b"x"), github_token=None)
    with pytest.raises(GitHubConfigError):
        no_token.client.download_repository_archive(REPO, SHA, max_bytes=10)


def test_archive_redirect_to_an_unlisted_host_is_refused_without_a_request() -> None:
    h = Harness(
        lambda r: httpx.Response(302, headers={"Location": "https://evil.example.net/repo.tgz"})
    )
    with pytest.raises(GitHubUpstreamError, match="not allowed") as info:
        h.client.download_repository_archive(REPO, SHA, max_bytes=100)
    assert [r.url.host for r in h.requests] == ["api.github.com"]
    assert "evil.example.net" not in str(info.value)
    assert TOKEN not in str(info.value)


@pytest.mark.parametrize(
    "location",
    [
        "https://codeload.github.com.evil.example/x",
        "https://evil.example/codeload.github.com/x",
        "https://codeload.github.com:8443/x",
        "https://raw.githubusercontent.com/x",
    ],
)
def test_archive_redirect_lookalike_hosts_are_refused(location: str) -> None:
    h = Harness(lambda r: httpx.Response(302, headers={"Location": location}))
    with pytest.raises(GitHubUpstreamError):
        h.client.download_repository_archive(REPO, SHA, max_bytes=100)
    assert len(h.requests) == 1


def test_archive_redirect_to_the_api_origin_is_followed_with_authorization() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(SHA):
            return httpx.Response(302, headers={"Location": "/repos/octo/demo/zipball/moved"})
        return respond(200, b"tar")

    h = Harness(handler)
    assert h.client.download_repository_archive(REPO, SHA, max_bytes=100) == b"tar"
    assert h.requests[1].headers["Authorization"] == f"Bearer {TOKEN}"


def test_log_redirects_keep_accepting_other_https_hosts() -> None:
    storage = "https://pipelines.blob.example.net/logs/7"
    h = Harness(
        lambda r: (
            httpx.Response(302, headers={"Location": storage})
            if r.url.host == "api.github.com"
            else respond(200, b"log")
        )
    )
    assert h.client.download_job_log(REPO, 7) == b"log"


def test_archive_download_has_an_overall_deadline() -> None:
    clock = _FakeClock()
    body = b"x" * 50
    h = Harness(
        lambda r: _drip_response(clock, body, step=1.0), clock=clock, archive_download_timeout_s=10
    )
    with pytest.raises(GitHubTimeoutError):
        h.client.download_repository_archive(REPO, SHA, max_bytes=1000)
    assert len(h.requests) == 1  # past the deadline nothing is retried
    assert h.sleeps == []


def test_archive_deadline_spans_redirect_hops_and_retries() -> None:
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        clock.now += 6.0
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"Location": "https://codeload.github.com/x"})
        return httpx.Response(503)

    h = Harness(handler, clock=clock, archive_download_timeout_s=10)
    with pytest.raises(GitHubTimeoutError):
        h.client.download_repository_archive(REPO, SHA, max_bytes=1000)
    assert len(h.requests) == 2  # the 503 is not retried: 12 s have passed


def test_archive_within_the_deadline_succeeds_even_when_slower_than_the_json_deadline() -> None:
    clock = _FakeClock()
    body = b"tarball"
    h = Harness(
        lambda r: _drip_response(clock, body, step=1.0), clock=clock, archive_download_timeout_s=60
    )
    assert h.client.download_repository_archive(REPO, SHA, max_bytes=1000) == body
