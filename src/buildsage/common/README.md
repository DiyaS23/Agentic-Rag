# common

**Responsibility.** Cross-cutting services shared by every package. No business logic.

**Owner.** Shared. Changes need a PR approved by both developers.

| Module | Purpose |
|---|---|
| `settings.py` | `Settings` and `load_settings()`: typed configuration from environment variables and `.env`, validated at startup. The GitHub token is a masked `SecretStr`. |
| `errors.py` | `BuildSageError` and its subclasses per boundary. Messages are redacted. `to_error_info()` gives the safe `ErrorInfo`. |
| `redaction.py` | `Redactor`: exact configured secrets plus token, key, JWT, key-value and private-key patterns. Idempotent. |
| `logging.py` | `configure_logging()`, `log_context()`: investigation, run, job and component context. A redaction filter on every handler. |
| `llm.py` | `OllamaLLMClient`: local-only chat client with JSON-schema output, bounded retries and typed errors. |
| `prompting.py` | `PromptFramer`: untrusted data in random-boundary data blocks, escaped markers, priority-based token budget. |

**Interface.** Use the protocols in `buildsage.contracts.protocols` at module boundaries. Construct
`OllamaLLMClient` only in composition code (the orchestrator), and inject it.

**Test.** `uv run pytest tests/common`. Everything runs offline. `httpx.MockTransport` replaces the
Ollama server. The only test that needs a real server is marked `ollama` and skips itself if none
is running.
