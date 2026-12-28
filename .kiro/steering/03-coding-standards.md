---
inclusion: always
---

# BuildSage: Development and Coding Standards

## Python Conventions

- Follow PEP 8 and PEP 257. Use `snake_case` for functions and variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.
- Type hints are required on all function signatures and public attributes. Code should pass a type checker. The specific tool (for example mypy or pyright) and formatter/linter are open decisions.
- Prefer small, single-purpose functions and modules. No hidden global state.
- Use `pathlib`, context managers, and `enum` where appropriate.
- Python version is an open decision. Pin it once chosen.

## Modularity

- Organize by feature/domain module with clear public interfaces, not by technical layer only.
- Depend on abstractions (Protocols or abstract base classes) at module boundaries, especially retrievers, GitHub client, and LLM client, so each can be faked in tests.
- Modules own their storage adapters. No cross-module reads of another module's storage.
- No circular imports. Shared code lives only in the shared-contracts package.
- Exact directory layout is decided in the architecture stage. Do not create a layout ahead of that.

## Pydantic Schemas

- All data crossing a module, agent, API, or storage boundary is a Pydantic model.
- Shared schemas live in one shared package and change only through the coordination process in `04-collaboration.md`.
- Models are strict where practical, with explicit field types, constraints, and docstrings. Prefer immutable models for evidence objects.
- Schemas are versioned. Breaking changes require a version bump and agreement from both developers.
- LLM output is parsed and validated against a schema. Invalid output is a handled error, never passed along unvalidated.

## Error Handling

- Define a small hierarchy of project-specific exceptions. Do not use bare `except:` or swallow errors silently.
- Catch exceptions at boundaries (GitHub API, Ollama, ChromaDB, SQLite, file IO) and convert to typed errors with context.
- Handle expected failures explicitly: inaccessible repository, rate limit, missing logs, expired logs, Ollama unavailable, empty retrieval, malformed LLM output.
- Fail safe: partial results are labeled partial. Never fill gaps with fabricated data.
- API errors return structured responses with appropriate HTTP status codes and no internal details or secrets.

## Logging

- Use the standard `logging` module with module-level loggers. No `print` in application code.
- Log events with enough context to debug (run ID, investigation ID, component) but never secrets, tokens, or full raw logs or source files at INFO level.
- Use levels consistently: DEBUG for detail, INFO for lifecycle, WARNING for recoverable problems, ERROR for failures.

## Configuration Management

- Configuration comes from environment variables, loaded into a typed settings object, with documented defaults.
- Secrets (GitHub token) are environment variables only. Provide a `.env.example` with placeholders and keep `.env` in `.gitignore`.
- Model names, chunk sizes, top-k values, timeouts, and paths are configurable, not hardcoded.

## Testing Standards

- Use pytest. Tests mirror module structure.
- Unit tests cover pure logic. Integration tests cover module boundaries with fakes. Few end-to-end tests cover the whole flow.
- Tests must not call the real GitHub API or require internet. Use fixtures and recorded or synthetic data.
- Tests must run without a GPU. LLM-dependent tests use a fake LLM client by default. Any test needing real Ollama is marked and optional.
- Each developer's module has its own fixtures and datasets (see `04-collaboration.md`).
- Every bug fix includes a regression test. Every new feature includes tests for success, failure, and edge cases (empty input, huge logs, malformed data, insufficient evidence).
- Evaluation tests for retrieval and recommendations are separate from unit tests (see `05-ai-rag-agent-principles.md`).
- CI (GitHub Actions) runs tests on pull requests. The workflow is built in a later stage.

## Documentation Expectations

- Public modules, classes, and functions have docstrings stating purpose, inputs, outputs, and raised errors.
- Each module has a short README explaining its responsibility, interface, and how to test it.
- Design decisions that are non-obvious are recorded briefly as decision notes.
- Keep the root README current: setup, run, test, and architecture overview.
- Documentation is part of the definition of done for each stage.

## Definition of Done (Any Change)

- Meets the stage's acceptance criteria.
- Typed, tested, and documented.
- No secrets, no new unapproved dependencies, no paid services.
- Reviewed by the other developer through a pull request.
