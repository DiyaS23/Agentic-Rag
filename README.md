# BuildSage

**Agentic AI-powered CI/CD failure investigation.** BuildSage reads a failed GitHub Actions run,
analyzes the logs, investigates the source code, retrieves troubleshooting knowledge through two
independent RAG systems, and produces an evidence-based investigation report. Everything runs
locally on CPU at zero cost: Ollama for the LLM, Sentence Transformers for embeddings, ChromaDB and
SQLite for storage.

Project documents live in `.kiro/steering/` (principles) and `.kiro/specs/buildsage-requirements/`
(`requirements.md`, `design.md`, `tasks.md`).

> Status: Phase 1 (foundation and shared contracts). The pipeline, both RAG systems, the agents,
> the orchestration, the API and the UI are not implemented yet.

## Setup

Requirements: Python 3.12 (pinned in `.python-version`) and [uv](https://docs.astral.sh/uv/).

```powershell
# Create .venv/ and install the locked dependencies (including dev tools) in editable mode
uv sync --locked

# Local configuration (optional for offline work; never commit .env)
Copy-Item .env.example .env
```

Run the checks (the same ones CI runs on every pull request):

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -m "not ollama and not eval"
```

Test markers: `ollama` (needs a local Ollama server), `eval` (retrieval or recommendation
evaluation) and `slow`. The default CI suite needs no network, no GPU and no Ollama.

To try the optional Ollama smoke test, install [Ollama](https://ollama.com/), run
`ollama pull qwen2.5:3b`, then `uv run pytest -m ollama`.

## Layout

```
src/buildsage/
  contracts/   shared Pydantic schemas, protocols, enums, fakes and stubs (contracts/testing)
  common/      settings, errors, logging, redaction, LLM client, prompt framing
  pipeline/    GitHub integration, log processing, classification         (Developer A)
  code_rag/    Code-Aware RAG                                              (Developer A)
  knowledge_rag/                                                           (Developer B)
  agents/      log_analysis, code_investigation (A); knowledge_retrieval, fix_recommendation (B)
  synthesis/ validation/ reporting/ orchestration/ persistence/ api/       (shared)
tests/         mirrors src/; tests/contracts is shared
```

Ownership and the pull request process are in [CONTRIBUTING.md](CONTRIBUTING.md). Approved and
provisional decisions are recorded in [docs/decisions.md](docs/decisions.md). The CODEOWNERS file
contains placeholder handles that must be replaced with real GitHub usernames before ownership
rules can be relied on.

## Security notes

* The GitHub token is read from the `GITHUB_TOKEN` environment variable only. Use a fine-grained,
  read-only token (Actions: read, Contents: read).
* Secrets are redacted from logs, prompts and error messages. Logs, source code and retrieved
  documents are treated as untrusted data and are never executed.
