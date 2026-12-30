"""Local Ollama client with JSON-schema structured output.

Properties (task 3.1):

* **Local only.** The base URL must be ``localhost``, ``127.0.0.1`` or ``::1`` unless
  ``allow_non_local_llm_host`` is set explicitly. Redirects are not followed, and proxy
  environment variables are ignored, so a request cannot be diverted to another host.
* **Structured output.** The Pydantic schema is sent as the chat ``format``. The reply is parsed
  and validated. Invalid output is an error, never a return value.
* **Bounded.** Per-call timeout, output token limit, temperature from settings, and a bounded
  number of retries with exponential backoff and jitter. Only transient failures (connection
  errors, timeouts, 5xx) and malformed output are retried. A missing model or a 4xx is not.
* **Safe errors.** Messages never contain the prompt, the model output, response bodies or
  secrets. Untrusted model output is never copied into an exception or a log line.

Calls are synchronous, matching the ``LLMClient`` protocol.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, Final, Self, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from buildsage.common.errors import (
    ConfigurationError,
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from buildsage.common.settings import Settings, is_local_host

ModelT = TypeVar("ModelT", bound=BaseModel)

logger = logging.getLogger(__name__)

_CHAT_PATH: Final = "/api/chat"
_TAGS_PATH: Final = "/api/tags"


class _Transient(Exception):  # noqa: N818 - internal control-flow signal
    """A failure worth retrying. ``final`` is the typed error raised if retries run out."""

    def __init__(self, reason: str, final: LLMError) -> None:
        super().__init__(reason)
        self.reason = reason
        self.final = final


def _normalize_model(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class OllamaLLMClient:
    """``LLMClient`` implementation for a local Ollama server.

    Args:
        settings: Endpoint, model, timeout, token limit, temperature, context window, retries.
        transport: HTTP transport. Tests pass ``httpx.MockTransport``, so no server is needed.
        model: Model override, for example ``settings.ollama_fallback_model``.
        sleep: Sleep function for backoff (injected by tests).
        rng: Random source for jitter (injected by tests).

    Raises:
        ConfigurationError: The endpoint is not local and ``allow_non_local_llm_host`` is false.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        model: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if not settings.allow_non_local_llm_host and not is_local_host(settings.ollama_base_url):
            msg = "refusing to send data to a non-local LLM host"
            raise ConfigurationError(msg, code="config.llm_host_not_local")
        self._settings = settings
        self._model = model or settings.ollama_model
        self._sleep = sleep
        self._rng = rng or random.Random()  # noqa: S311 - jitter only, not security-relevant
        self._client = httpx.Client(
            base_url=settings.ollama_base_url,
            transport=transport,
            timeout=httpx.Timeout(settings.llm_timeout_s),
            follow_redirects=False,
            trust_env=False,
        )

    # ------------------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def model_name(self) -> str:
        """The model this client calls."""
        return self._model

    # ------------------------------------------------------------------------------ availability
    def is_available(self) -> bool:
        """Return whether Ollama answers and the configured model is installed."""
        try:
            response = self._client.get(_TAGS_PATH, timeout=self._settings.llm_health_timeout_s)
            if response.status_code != httpx.codes.OK:
                return False
            models = response.json().get("models", [])
            installed = {
                _normalize_model(str(m.get("name", ""))) for m in models if isinstance(m, dict)
            }
        except (httpx.HTTPError, ValueError, AttributeError):
            return False
        return _normalize_model(self._model) in installed

    # ------------------------------------------------------------------------------ generation
    def generate_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[ModelT],
        timeout_s: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelT:
        """Call the chat endpoint and return a validated instance of ``schema``.

        Args:
            system: Trusted instructions.
            prompt: User message. Untrusted data must already be framed.
            schema: Pydantic model the output must match.
            timeout_s: Per-attempt timeout. Defaults to ``settings.llm_timeout_s``.
            max_tokens: Output token limit. Defaults to ``settings.llm_max_tokens``.

        Raises:
            LLMUnavailableError: Unreachable server, server error after retries, or the model is
                not installed.
            LLMTimeoutError: Every attempt timed out.
            LLMInvalidOutputError: Every attempt returned invalid JSON or schema-violating output.
            LLMError: The server rejected the request (4xx other than a missing model).
            ValueError: ``timeout_s`` or ``max_tokens`` is not positive.
        """
        timeout = self._settings.llm_timeout_s if timeout_s is None else timeout_s
        limit = self._settings.llm_max_tokens if max_tokens is None else max_tokens
        if timeout <= 0 or limit < 1:
            msg = "timeout_s and max_tokens must be positive"
            raise ValueError(msg)
        body = self._request_body(system, prompt, schema, limit)
        attempts = 1 + self._settings.llm_max_retries
        for attempt in range(1, attempts + 1):
            try:
                return self._attempt(body, schema, timeout)
            except _Transient as transient:
                if attempt == attempts:
                    logger.warning(
                        "LLM call failed after %d attempts (%s)", attempts, transient.reason
                    )
                    raise transient.final from None
                delay = self._backoff(attempt)
                logger.warning(
                    "LLM attempt %d/%d failed (%s); retrying in %.2fs",
                    attempt,
                    attempts,
                    transient.reason,
                    delay,
                )
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _request_body(
        self, system: str, prompt: str, schema: type[BaseModel], max_tokens: int
    ) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {
                "temperature": self._settings.llm_temperature,
                "num_predict": max_tokens,
                "num_ctx": self._settings.llm_context_tokens,
            },
        }

    def _backoff(self, attempt: int) -> float:
        base = self._settings.retry_backoff_base_s * (2 ** (attempt - 1))
        capped = min(base, self._settings.retry_backoff_max_s)
        return capped * (0.5 + self._rng.random() / 2)

    def _attempt(self, body: dict[str, Any], schema: type[ModelT], timeout_s: float) -> ModelT:
        content = self._chat(body, timeout_s)
        try:
            return schema.model_validate_json(content)
        except ValidationError as exc:
            reason = f"output failed schema validation ({len(exc.errors())} problems)"
            raise _Transient(reason, LLMInvalidOutputError(reason)) from None

    def _chat(self, body: dict[str, Any], timeout_s: float) -> str:
        try:
            response = self._client.post(_CHAT_PATH, json=body, timeout=timeout_s)
        except httpx.TimeoutException:
            timeout_error = LLMTimeoutError(f"LLM call timed out after {timeout_s:g}s")
            raise _Transient("timeout", timeout_error) from None
        except httpx.TransportError:
            conn_error = LLMUnavailableError("cannot reach the local Ollama server")
            raise _Transient("connection error", conn_error) from None

        status = response.status_code
        if status == httpx.codes.NOT_FOUND:
            msg = f"model {self._model!r} is not installed; run `ollama pull {self._model}`"
            raise LLMUnavailableError(msg, retryable=False, details={"model": self._model})
        if status >= httpx.codes.INTERNAL_SERVER_ERROR:
            server_error = LLMUnavailableError(f"Ollama server error (HTTP {status})")
            raise _Transient(f"HTTP {status}", server_error)
        if status != httpx.codes.OK:
            msg = f"Ollama rejected the request (HTTP {status})"
            raise LLMError(msg, details={"status": str(status)})
        return self._extract_content(response)

    @staticmethod
    def _extract_content(response: httpx.Response) -> str:
        try:
            content = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError):
            reason = "response is not a chat message"
            raise _Transient(reason, LLMInvalidOutputError(reason)) from None
        if not isinstance(content, str) or not content.strip():
            reason = "response has no content"
            raise _Transient(reason, LLMInvalidOutputError(reason))
        try:
            json.loads(content)
        except ValueError:
            reason = "output is not valid JSON"
            raise _Transient(reason, LLMInvalidOutputError(reason)) from None
        return content
