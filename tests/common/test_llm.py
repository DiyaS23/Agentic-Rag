"""Unit tests for the Ollama client (task 3.1). All HTTP goes through ``httpx.MockTransport``."""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from buildsage.common.errors import (
    ConfigurationError,
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from buildsage.common.llm import OllamaLLMClient
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.protocols import LLMClient

TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" * 2


class Answer(BaseModel):
    """Schema used by the tests."""

    summary: str
    score: int


GOOD = json.dumps({"summary": "ok", "score": 3})


def chat_reply(content: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"message": {"role": "assistant", "content": content}})


class Server:
    """Scripted mock server: a list of handlers, one per request, the last one repeats."""

    def __init__(self, *steps: Callable[[httpx.Request], httpx.Response]) -> None:
        self.steps = steps
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        index = min(len(self.requests), len(self.steps) - 1)
        self.requests.append(request)
        return self.steps[index](request)


def make_client(
    server: Server, settings: Settings | None = None, **kw: Any
) -> tuple[OllamaLLMClient, list[float]]:
    sleeps: list[float] = []
    client = OllamaLLMClient(
        settings or load_settings(env_file=None),
        transport=httpx.MockTransport(server),
        sleep=sleeps.append,
        rng=random.Random(1),
        **kw,
    )
    return client, sleeps


def ok(content: str = GOOD) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _: chat_reply(content)


def status(code: int) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _: httpx.Response(code, json={"error": "details that must not leak"})


def boom(exc: Exception) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return handler


def call(client: OllamaLLMClient, **kw: Any) -> Answer:
    return client.generate_structured(system="sys", prompt="user", schema=Answer, **kw)


# --------------------------------------------------------------------------- success path
def test_returns_a_validated_model_and_satisfies_the_protocol() -> None:
    client, _ = make_client(Server(ok()))
    assert call(client) == Answer(summary="ok", score=3)
    assert isinstance(client, LLMClient)
    assert client.model_name == "qwen2.5:3b"


def test_request_uses_the_local_chat_endpoint_schema_and_settings() -> None:
    settings = load_settings(
        env_file=None, llm_temperature=0.2, llm_max_tokens=300, llm_context_tokens=2048
    )
    server = Server(ok())
    client, _ = make_client(server, settings)
    call(client)
    request = server.requests[0]
    assert request.method == "POST"
    assert request.url == "http://localhost:11434/api/chat"
    body = json.loads(request.content)
    assert body["model"] == "qwen2.5:3b"
    assert body["stream"] is False
    assert body["format"] == Answer.model_json_schema()
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "user"},
    ]
    assert body["options"] == {"temperature": 0.2, "num_predict": 300, "num_ctx": 2048}


def test_per_call_overrides_for_timeout_and_token_limit() -> None:
    server = Server(ok())
    client, _ = make_client(server)
    call(client, timeout_s=7.0, max_tokens=64)
    assert json.loads(server.requests[0].content)["options"]["num_predict"] == 64
    assert server.requests[0].extensions["timeout"]["read"] == 7.0


def test_default_timeout_comes_from_settings() -> None:
    settings = load_settings(env_file=None, llm_timeout_s=33.0)
    server = Server(ok())
    client, _ = make_client(server, settings)
    call(client)
    assert server.requests[0].extensions["timeout"]["read"] == 33.0


def test_model_override_selects_the_fallback_model() -> None:
    settings = load_settings(env_file=None)
    server = Server(ok())
    client, _ = make_client(server, settings, model=settings.ollama_fallback_model)
    call(client)
    assert json.loads(server.requests[0].content)["model"] == "qwen2.5:1.5b"


@pytest.mark.parametrize(
    ("kw", "message"), [({"timeout_s": 0}, "positive"), ({"max_tokens": 0}, "positive")]
)
def test_invalid_call_arguments(kw: dict[str, Any], message: str) -> None:
    client, _ = make_client(Server(ok()))
    with pytest.raises(ValueError, match=message):
        call(client, **kw)


# --------------------------------------------------------------------------- retries
def test_transient_server_error_is_retried_then_succeeds() -> None:
    server = Server(status(503), status(500), ok())
    client, sleeps = make_client(server)
    assert call(client).score == 3
    assert len(server.requests) == 3
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0] * 0.9  # exponential backoff (with jitter)


def test_retries_are_bounded_by_settings() -> None:
    settings = load_settings(env_file=None, llm_max_retries=1)
    server = Server(status(503))
    client, sleeps = make_client(server, settings)
    with pytest.raises(LLMUnavailableError):
        call(client)
    assert len(server.requests) == 2
    assert len(sleeps) == 1


def test_zero_retries_means_one_attempt() -> None:
    settings = load_settings(env_file=None, llm_max_retries=0)
    server = Server(status(503))
    client, sleeps = make_client(server, settings)
    with pytest.raises(LLMUnavailableError):
        call(client)
    assert len(server.requests) == 1
    assert sleeps == []


def test_backoff_is_capped() -> None:
    settings = load_settings(
        env_file=None, llm_max_retries=6, retry_backoff_base_s=1.0, retry_backoff_max_s=2.0
    )
    client, sleeps = make_client(Server(status(503)), settings)
    with pytest.raises(LLMUnavailableError):
        call(client)
    assert max(sleeps) <= 2.0


def test_timeouts_become_llm_timeout_error() -> None:
    server = Server(boom(httpx.ReadTimeout("slow")))
    client, _ = make_client(server)
    with pytest.raises(LLMTimeoutError) as info:
        call(client)
    assert info.value.retryable
    assert len(server.requests) == 3  # 1 + llm_max_retries (2)


def test_connection_errors_become_llm_unavailable_error() -> None:
    server = Server(boom(httpx.ConnectError("refused")))
    client, _ = make_client(server)
    with pytest.raises(LLMUnavailableError) as info:
        call(client)
    assert info.value.retryable
    assert "refused" not in str(info.value)


def test_timeout_then_success() -> None:
    server = Server(boom(httpx.ReadTimeout("slow")), ok())
    client, _ = make_client(server)
    assert call(client).summary == "ok"


# --------------------------------------------------------------------------- malformed output
@pytest.mark.parametrize(
    "content",
    [
        "not json at all",
        "[1, 2]",
        '{"summary": "x"}',
        '{"summary": "x", "score": "high"}',
        "",
        "   ",
    ],
)
def test_malformed_output_is_retried_then_raises_invalid_output(content: str) -> None:
    server = Server(ok(content))
    client, _ = make_client(server)
    with pytest.raises(LLMInvalidOutputError) as info:
        call(client)
    assert len(server.requests) == 3
    assert content.strip() == "" or content not in str(info.value)


def test_malformed_then_valid_output_recovers() -> None:
    server = Server(ok("oops"), ok('{"summary": "x"}'), ok())
    client, _ = make_client(server)
    assert call(client).score == 3
    assert len(server.requests) == 3


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>nope</html>"),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, json={"message": {"content": 5}}),
        httpx.Response(200, json=[]),
    ],
)
def test_unexpected_response_bodies_are_invalid_output(response: httpx.Response) -> None:
    client, _ = make_client(Server(lambda _: response))
    with pytest.raises(LLMInvalidOutputError):
        call(client)


def test_prompt_injection_in_the_output_cannot_widen_the_schema() -> None:
    hostile = json.dumps({"summary": "ok", "score": 1, "run": "rm -rf /"})
    client, _ = make_client(Server(ok(hostile)))
    # Answer ignores unknown keys by default; the point is that the result is still a typed Answer.
    result = call(client)
    assert isinstance(result, Answer)
    assert not hasattr(result, "run")


# --------------------------------------------------------------------------- non-retryable
def test_missing_model_is_not_retried_and_names_the_fix() -> None:
    server = Server(status(404))
    client, sleeps = make_client(server)
    with pytest.raises(LLMUnavailableError, match=r"ollama pull qwen2\.5:3b") as info:
        call(client)
    assert len(server.requests) == 1
    assert sleeps == []
    assert not info.value.retryable


def test_client_errors_are_not_retried_and_do_not_leak_the_body() -> None:
    server = Server(status(400))
    client, _ = make_client(server)
    with pytest.raises(LLMError) as info:
        call(client)
    assert len(server.requests) == 1
    assert "must not leak" not in str(info.value)
    assert type(info.value) is LLMError


# --------------------------------------------------------------------------- availability
def tags(*names: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _: httpx.Response(200, json={"models": [{"name": n} for n in names]})


def test_is_available_checks_the_installed_models() -> None:
    client, _ = make_client(Server(tags("qwen2.5:3b", "other:1b")))
    assert client.is_available()
    client2, _ = make_client(Server(tags("other:1b")))
    assert not client2.is_available()


def test_is_available_matches_the_latest_tag() -> None:
    settings = load_settings(env_file=None, ollama_model="phi3")
    client, _ = make_client(Server(tags("phi3:latest")), settings)
    assert client.is_available()


@pytest.mark.parametrize(
    "handler",
    [
        boom(httpx.ConnectError("down")),
        boom(httpx.ReadTimeout("slow")),
        status(500),
        lambda _: httpx.Response(200, text="not json"),
        lambda _: httpx.Response(200, json={"models": "bad"}),
        lambda _: httpx.Response(200, json=[]),
    ],
)
def test_is_available_is_false_instead_of_raising(
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    client, _ = make_client(Server(handler))
    assert client.is_available() is False


# --------------------------------------------------------------------------- security
def test_non_local_host_is_refused_by_default() -> None:
    settings = load_settings(
        env_file=None, ollama_base_url="http://example.com:11434", allow_non_local_llm_host=True
    )
    bypassed = settings.model_copy(update={"allow_non_local_llm_host": False})
    with pytest.raises(ConfigurationError, match="non-local"):
        OllamaLLMClient(bypassed, transport=httpx.MockTransport(Server(ok())))


def test_explicitly_allowed_non_local_host_works() -> None:
    settings = load_settings(
        env_file=None, ollama_base_url="http://gpu-box.lan:11434", allow_non_local_llm_host=True
    )
    server = Server(ok())
    client, _ = make_client(server, settings)
    call(client)
    assert server.requests[0].url.host == "gpu-box.lan"


def test_redirects_are_not_followed() -> None:
    def redirect(_: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"Location": "http://evil.example/steal"})

    server = Server(redirect)
    client, _ = make_client(server)
    with pytest.raises(LLMError):
        call(client)
    assert len(server.requests) == 1
    assert all(r.url.host == "localhost" for r in server.requests)


@pytest.fixture
def llm_log() -> Iterator[list[logging.LogRecord]]:
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Capture(level=logging.DEBUG)
    log = logging.getLogger("buildsage.common.llm")
    old_level = log.level
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    yield records
    log.removeHandler(handler)
    log.setLevel(old_level)


def test_prompt_secrets_and_output_never_appear_in_errors_or_logs(
    llm_log: list[logging.LogRecord],
) -> None:
    secret_output = f"model says {TOKEN}"
    server = Server(ok(secret_output))
    client, _ = make_client(server)
    with pytest.raises(LLMInvalidOutputError) as info:
        client.generate_structured(system="s", prompt=f"data with {TOKEN} inside", schema=Answer)
    everything = (
        str(info.value) + repr(info.value.details) + "\n".join(r.getMessage() for r in llm_log)
    )
    assert TOKEN not in everything
    assert "data with" not in everything
    assert llm_log, "retries should be logged"


def test_context_manager_closes_the_client() -> None:
    with OllamaLLMClient(
        load_settings(env_file=None), transport=httpx.MockTransport(Server(ok()))
    ) as c:
        assert call(c).score == 3
    with pytest.raises(RuntimeError):
        call(c)


@pytest.mark.ollama
def test_real_ollama_smoke() -> None:
    """Optional: needs a running Ollama with the configured model. Excluded from CI."""
    settings = load_settings(env_file=None)
    with OllamaLLMClient(settings) as client:
        if not client.is_available():
            pytest.skip("Ollama or the configured model is not available")

        class Reply(BaseModel):
            answer: str

        reply = client.generate_structured(
            system="Answer in JSON.",
            prompt='Return {"answer": "pong"}.',
            schema=Reply,
            max_tokens=64,
        )
        assert reply.answer
