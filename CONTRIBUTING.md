# Contributing to BuildSage

Two developers build BuildSage. The split below is fixed. Changing it needs both developers'
explicit agreement. The source of truth is `.kiro/steering/04-collaboration.md` and the Ownership
Map in `.kiro/specs/buildsage-requirements/tasks.md`.

## Ownership

| Developer | Area | Branch |
|---|---|---|
| **A** | Pipeline Intelligence and Code-Aware RAG: GitHub integration, run and log collection, log preprocessing, failure classification, Log Analysis Agent, Code Investigation Agent, source extraction, chunking, code embeddings, code index and retrieval, code retrieval evaluation | `feature/dev-a-pipeline-intelligence` |
| **B** | Knowledge RAG and Recommendation Intelligence: troubleshooting knowledge base, incident records, ingestion and validation, chunking, embeddings, knowledge index and retrieval, Knowledge Retrieval Agent, Fix Recommendation Agent, knowledge and recommendation evaluation | `feature/dev-b-knowledge-rag` |

### Directory ownership

| Path | Owner |
|---|---|
| `src/buildsage/pipeline/`, `code_rag/`, `agents/log_analysis/`, `agents/code_investigation/` | A |
| `datasets/dev_a/`, `evaluation/code_rag/`, and the matching `tests/` folders | A |
| `src/buildsage/knowledge_rag/`, `agents/knowledge_retrieval/`, `agents/fix_recommendation/` | B |
| `knowledge_base/`, `datasets/dev_b/`, `evaluation/knowledge_rag/`, and the matching `tests/` folders | B |
| `src/buildsage/contracts/`, `common/`, `synthesis/`, `validation/`, `reporting/`, `orchestration/`, `persistence/`, `api/`, `ui/`, `evaluation/end_to_end/`, `tests/contracts/`, `tests/common/`, `tests/e2e/`, root configuration files (`pyproject.toml`, `uv.lock`, `.github/`) | Shared (a lead per task, the other developer reviews) |

`.github/CODEOWNERS` enforces this through review rules. **Before the first pull request, replace
the placeholders `@DEV_A_GITHUB_HANDLE` and `@DEV_B_GITHUB_HANDLE` in that file with the real GitHub
usernames.** Until then GitHub does not request those reviews, so ownership is not enforced and must
not be relied on.

### Shared files

Shared paths change only through a pull request into `develop` that **both** developers approve.
Each shared task has a lead and a reviewer (see `tasks.md`). The lead writes, the reviewer approves.

### Rules that keep us independent

1. Work behind the shared contracts and protocols. Never code against the other developer's
   implementation. `tests/contracts/test_import_boundaries.py` fails the build if A's packages import
   B's packages or the reverse, or if either imports `orchestration`, `api` or `ui`.
2. Use your own synthetic datasets, fixtures and test doubles. The shared fakes and stubs are in
   `src/buildsage/contracts/testing/`.
3. If you need something in the other developer's area, open an issue or discussion. Do not edit it.
4. No cross-reads of another module's storage.

## Branches and pull requests

| Branch | Purpose |
|---|---|
| `main` | Stable. **No direct commits, ever.** |
| `develop` | Integration. Everything arrives through reviewed pull requests. |
| `feature/dev-a-pipeline-intelligence` | Developer A's work |
| `feature/dev-b-knowledge-rag` | Developer B's work |
| `feature/shared-<topic>` | Short-lived branches for shared work, cut from `develop` |

1. Branch from `develop`. Commit small, focused changes with the message style
   `<area>: <imperative summary>`, for example `code_rag: add structural Java chunker`.
2. Open a pull request **into `develop`**. Keep it small. One subtask group per PR is a good size.
3. Fill in the pull request template.
4. The other developer reviews every PR. You do not approve your own PR.
5. CI must pass before merge.
6. Merge `develop` into your feature branch regularly to pick up contract changes.
7. Do not force-push shared branches. Do not rewrite or overwrite the other developer's work.
8. `develop` is merged into `main` only at agreed milestones (after checkpoints 19, 24, 30 and 32).
9. AI assistants (Kiro) do not change branches, commit, push or merge unless explicitly asked.

## Contract-change process

Contracts live in `src/buildsage/contracts/`. They are the only interface between the two
developers' packages, so they change deliberately.

1. Open an issue or discussion describing the change and why it is needed. Give advance notice.
2. Make the change in a **dedicated PR that touches only `contracts/`** and the matching fixtures,
   factories and strategies.
3. Prefer additive changes (a new optional field with a default). They bump the **minor** part of
   `SCHEMA_VERSION`.
4. A breaking change (removing or renaming a field, changing a type, tightening a constraint, changing
   an enum value) bumps the **major** part and needs a migration note in the PR.
5. Both developers must approve. The contract round-trip, retrieval contract and import-boundary tests
   must pass.
6. After merge, the other developer merges `develop` into their branch.

Protocol calls are synchronous (see `docs/decisions.md`). Code that runs inside FastAPI must never call
them directly from an `async def` handler. Run them in a background worker thread, a thread pool
or a plain `def` endpoint, so the event loop is not blocked.

Real retrievers register with the shared contract test suites from their own test folder
(`tests/code_rag/contract_registration.py` or `tests/knowledge_rag/contract_registration.py`). They
call `register_retriever_factory(...)` from `tests/contracts/retriever_registry.py`. No edit to a
shared test file is needed. This is **test-only** registration.

The running application finds the real retrievers through **production** registration, which is
separate. Developer A owns `src/buildsage/code_rag/registration.py` and Developer B owns
`src/buildsage/knowledge_rag/registration.py`. Each defines `register(registrar)`.
`buildsage.common.retriever_registry.discover_retrievers()` imports both at startup, so neither
developer edits the other's module or the shared registry. Registration must be cheap: build the
index and load the embedder inside the factory, not at import time.

## Review requirements

* The reviewer is the developer who did not write the change.
* Check: acceptance criteria met, tests cover success, failure and edge cases, types and docstrings
  present, no secrets, no unapproved dependency, no paid service, ownership respected, contracts
  unchanged or versioned.
* Security: logs, source code and retrieved documents are untrusted data. Nothing executes them.
  There is no `eval`, `exec` or `shell=True` on external content.

## Testing expectations

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -m "not ollama and not eval"
```

* Every feature includes tests for success, failure and edge cases (empty input, huge logs,
  malformed data, insufficient evidence). Every bug fix includes a regression test.
* Property tests use Hypothesis with at least 100 examples (the default profile in
  `tests/conftest.py` enforces this).
* Tests must run offline, without a GPU and without a running Ollama. Use `FakeLLMClient`,
  `FakeEmbedder` and `FakeGitHubClient`. A test that needs real Ollama carries `@pytest.mark.ollama`.
  Evaluation runs carry `@pytest.mark.eval`. CI excludes both.
* Tests mirror the package layout. Each developer owns the tests of their packages.

## Dependencies and cost

Add dependencies sparingly. Each new one needs a clear requirement, a free and open-source licence,
Python 3.12 support, and approval from both developers. Pin versions with `uv add` and commit
`uv.lock`. Nothing may need a paid service, a hosted model or a cloud account.
