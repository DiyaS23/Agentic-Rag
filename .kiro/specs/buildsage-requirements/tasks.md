# Implementation Plan

## Overview

This plan breaks the BuildSage MVP into small coding, data-preparation, and testing tasks that implement `requirements.md` (SRS) and `design.md` (architecture). It is organized in seven phases. Developer A and Developer B can work in parallel from the moment the shared contracts are frozen (task 4).

- **Language:** Python. Exact version pending OD-1. The existing `.venv` uses Python 3.12.5.
- **Property-based testing:** Hypothesis, at least 100 examples per property. Each design property (P1 to P29) has exactly one property-test task, tagged `Feature: buildsage-requirements, Property N`.
- **Paths:** File paths follow the proposed layout in `design.md` (OD-4 pending). If the layout changes, the paths change but the tasks do not.
- **Optional tasks:** Marked `- [ ]*`. These are Could-priority or demo-only items.
- **Execution order:** Waves in the dependency graph show the *earliest* each task can start. Shared leads may schedule shared tasks later in their phase. Dependencies are mandatory; anything within one wave can run in parallel.

### Repository State (re-checked during the readiness review)

This is a snapshot, not a guarantee. **Re-check it before starting task 1.1.**

| Item | Observation at review time | Needs confirmation | Planned task |
|---|---|---|---|
| Files | Only `README.md`, `.kiro/` (steering and specs, committed on `develop` in `0e8b1ca` and `c6ec0d7`), and `.venv/` | That no source folders were added since | 1.1 |
| `.gitignore` | Does not exist | | 1.1 adds it |
| `.venv` | Untracked, Python 3.12.5 | Whether it is kept as the environment (OD-1, OD-2) | 1.1 |
| Local branches | `main`, `develop` (current) | | |
| Remote branches | `origin/main`, `origin/develop`, `origin/feature/dev-a-pipeline-intelligence`, and `origin/feature/dev-b-knowledge-rag` all exist. Both feature branches point at `bbf4532` (same as `main`), which is **behind `develop`**: they lack the steering and spec commits. | That neither developer has unpushed work on them | G-1 |
| Earlier setup work | History contains `SETUP: project skeleton, shared contracts, stubs, sample data, CI, compose, README`, later reverted (`bbf4532`). | Whether any of it should be reused. This plan does not depend on it. "Compose" (Docker Compose) is not in the approved stack, so it would need approval. | 1.1 (decide before starting) |

### Task Field Convention

Each subtask has these fields:

- **Owner:** the assigned developer (A, B, or Shared with a lead).
- **Depends on:** task IDs that must be done first.
- **Prereqs:** pending decisions or approvals the task needs. A task with a prereq may start with the recommended option, but it must not merge until the decision is approved.
- **Files:** the expected files or modules.
- **Output:** what the task produces.
- **Done when:** the acceptance criteria.
- **Tests:** the tests required.
- `_Requirements:_` the SRS acceptance criteria covered.

The task description is the checkbox line plus the Output.

## Phases

| Phase | Tasks | Purpose | Who |
|---|---|---|---|
| 1. Foundation and shared contracts | 1 to 4 | Skeleton, configuration, errors, logging, redaction, contracts v1, fakes and stubs, LLM client, prompt framing | Shared, both approve |
| 2. Independent parallel development | 5 to 13 | Datasets, GitHub, logs, classification, and Code-Aware RAG (A). Datasets and Knowledge RAG (B). | A and B in parallel |
| 3. Agent development | 14 to 19 | Four agents against stubs and fixtures, then against their owner's real RAG | A and B in parallel, shared cross-agent tests |
| 4. Integration and orchestration | 20 to 24 | Evidence validation, synthesis, reporting, LangGraph | Shared |
| 5. Application | 25 to 28 | SQLite persistence, FastAPI, Streamlit, full GitHub wiring | Shared |
| 6. Testing and evaluation | 29 to 30 | End-to-end, security, reliability, AI evaluation, performance measurement | Shared |
| 7. Finalization | 31 to 32 | Bug fixing, documentation, setup, demo | Shared |

Phase 4 and Phase 5 tasks that depend only on the contracts may start early, alongside Phase 2, using fakes. Wiring real modules into the graph (23.7) waits for checkpoint 19.

## Parallel Development Strategy

### Agree First (blocking: task 4 checkpoint)

1. Enumerations and schema version (2.1).
2. Evidence contracts and evidence ID derivation (2.2).
3. The retrieval contract and `Retriever` protocol (2.3).
4. The `Embedder`, `LLMClient`, `GitHubClient`, and `SourceProvider` protocols (2.4).
5. Pipeline contracts: `FailureClassification`, `LogSegment`, `LogFacts` (2.5).
6. Agent envelopes and agent input/output contracts (2.6).
7. Synthesis, report, validation, and state contracts (2.7). This draft can be refined later without blocking A or B.
8. Fakes, stubs, and fixture factories (2.8).

### Can Start Immediately

These depend on the skeleton only, before the contracts are frozen:

- Developer A: synthetic Java application and failure scenarios (5.1, 5.2).
- Developer B: document format specification, troubleshooting guides, incident records, and retrieval queries (11.1 to 11.4).

### Runs Simultaneously After Task 4

| Developer A | Developer B | Shared leads |
|---|---|---|
| GitHub client, collectors (6.x) | Knowledge loader, validator, chunker (12.1 to 12.5) | Evidence registry and validator (20.x) |
| Log preprocessing (7.x), classifier (8.x) | Embedder and index (12.6 to 12.9) | Synthesis (21.x), report (22.x) |
| Code-Aware RAG (9.x, 10.x) | Knowledge retrieval and evaluation (13.x) | State, wrapper, and graph with fake nodes (23.1 to 23.6) |
| Log Analysis and Code Investigation agents against stubs (14.x, 15.1 to 15.3) | Knowledge Retrieval and Fix Recommendation agents against stubs and fixtures (16.1 to 16.3, 17.x) | Persistence, API, and UI against fakes (25.x, 26.x, 27.x) |

### Mock Inputs and Fixtures

| Module | Mock or fixture used during independent development | Provided by |
|---|---|---|
| GitHub collectors (A) | `FakeGitHubClient` replaying run, job, and log fixtures | 2.8 + 5.3 |
| Code Investigation Agent (A) | `StubCodeRetriever` scripted responses, then the real Code-Aware RAG | 2.8 |
| Knowledge Retrieval Agent (B) | Fixture `FailureClassification` and `LogFacts`, and `StubKnowledgeRetriever` | 11.5 + 2.8 |
| Fix Recommendation Agent (B) | Fixture `FixRecommendationInput` built from schemas: mock log, code, knowledge, and root-cause outputs. **No Developer A code and no synthesizer.** | 11.5, 11.6 |
| All agents | `FakeLLMClient` (valid, invalid, malicious, timeout, unavailable) | 2.8 |
| Both RAGs | `FakeEmbedder` (deterministic vectors) for property tests | 2.8 |
| Synthesis, validator, report (Shared) | Fixture agent outputs | 11.5 + 2.8 |
| Graph (Shared) | Fake node functions | 23.3 |
| API and UI (Shared) | Fake runner and fixture reports | 26.x, 27.x |

### Integration Points

| Point | When | What happens |
|---|---|---|
| I-1 Contract conformance | 10.3 (A), 13.3 (B) | Each real retriever passes the shared contract suites (P11, P12) that the stubs already pass |
| I-2 Independent readiness | Checkpoint 19 | Both RAGs evaluated. All four agents pass with stubs and with their owner's real RAG. |
| I-3 RAG integration | 23.7 | Node adapters wire both real RAGs and agents into the graph. This is the first point where both developers' code runs together. |
| I-4 Application integration | 28.1 | The API runs the integrated graph |
| I-5 End-to-end | 29.x | Full scenarios |

### Avoiding Overlapping Ownership

- Each directory has exactly one owner (see the Ownership Map). `CODEOWNERS` (1.7) requires the other developer's review on shared paths.
- Developer A never edits `knowledge_rag/`, `agents/knowledge_retrieval/`, `agents/fix_recommendation/`, `datasets/dev_b/`, or `knowledge_base/`. Developer B never edits A's equivalents.
- Shared paths (`contracts/`, `common/`, `synthesis/`, `validation/`, `reporting/`, `orchestration/`, `persistence/`, `api/`, `ui/`, `tests/contracts/`) change only through PRs into `develop` approved by both developers.
- A needed change in the other developer's area is raised as an issue, never edited directly.
- The import-boundary test (2.12) fails if either side imports the other's packages.

### Validation Before Integration

Each developer runs these on their own branch before opening the readiness PR:

1. Lint, type check, and the full offline test suite of their own packages.
2. The shared contract suites with their real retriever registered (I-1).
3. Their own evaluation baseline (10.5 or 13.5), with results committed under `evaluation/results/`.
4. Agent tests with stubs, with fixtures, and with their own real RAG.
5. The import-boundary test and the security AST scan.

### Ownership Map (proposed layout, OD-4 pending)

| Path | Owner |
|---|---|
| `src/buildsage/pipeline/`, `src/buildsage/code_rag/`, `src/buildsage/agents/log_analysis/`, `src/buildsage/agents/code_investigation/` | A |
| `datasets/dev_a/`, `evaluation/code_rag/`, and the matching `tests/` folders | A |
| `src/buildsage/knowledge_rag/`, `src/buildsage/agents/knowledge_retrieval/`, `src/buildsage/agents/fix_recommendation/` | B |
| `knowledge_base/`, `datasets/dev_b/`, `evaluation/knowledge_rag/`, and the matching `tests/` folders | B |
| `src/buildsage/contracts/`, `common/`, `synthesis/`, `validation/`, `reporting/`, `orchestration/`, `persistence/`, `api/`, `ui/`, `evaluation/end_to_end/`, `tests/contracts/`, `tests/e2e/`, root configuration files | Shared (lead per task) |

## Git and Collaboration Workflow

Kiro does not run any Git commands. The developers run these steps.

| Step | Action |
|---|---|
| G-1 | The two feature branches already exist on `origin` but are behind `develop`. After the foundation work (tasks 1 to 4) is merged into `develop`, each developer brings their feature branch up to date with `develop` (merge, no force-push), then starts Phase 2 on it. If a developer prefers, they can recreate their branch from `develop` instead, but only if it has no work to keep. |
| G-2 | Shared foundation work (tasks 1 to 4) goes through short-lived branches `feature/shared-<topic>` into `develop`, each approved by both developers. |
| G-3 | Each developer commits small, focused changes to their feature branch. Proposed commit style: `<area>: <imperative summary>`, for example `code_rag: add structural Java chunker`. |
| G-4 | Each developer opens frequent small PRs from their feature branch into `develop`, at least one per completed subtask group. The other developer reviews every PR. CI must pass. |
| G-5 | Each developer regularly merges `develop` into their feature branch to pick up contract changes. Force-pushing shared branches is not allowed. |
| G-6 | A contract change goes through a dedicated PR touching only `contracts/` (and the matching fixtures), with a `SCHEMA_VERSION` bump for breaking changes and a migration note. Both developers approve. |
| G-7 | Shared Phase 4 to 6 work uses `feature/shared-<topic>` branches, led by the task lead and reviewed by the other developer. |
| G-8 | `develop` is merged into `main` only at the agreed milestones: after checkpoints 19, 24, 30, and 32. Nobody commits directly to `main`. |

PR checklist (task 1.7 template): tests added, contracts unchanged or version bumped, no secrets, no new dependency without approval, requirements referenced, ownership respected.

## Tasks

### Phase 1: Foundation and Shared Contracts

- [x] 1. Development foundation

  - [x] 1.1 Create the project skeleton, packaging, and ignore rules
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** none | **Prereqs:** OD-1, OD-2, OD-3, OD-4
    - **Files:** `pyproject.toml`, `src/buildsage/__init__.py`, empty package folders per the layout with `__init__.py`, `tests/`, `.gitignore` (including `.venv/`, `.env`, `data/`), `.env.example`, `README.md` stub section
    - **Output:** An installable package with pinned dependencies, the ruff and type-checker configuration, and pytest markers (`ollama`, `eval`, `slow`). Hypothesis configured with a profile of at least 100 examples.
    - **Done when:** `pip install -e .` (or the chosen tool) succeeds. `pytest` runs with zero tests. `.env` and `data/` are ignored. Only approved dependencies are listed. `tests/` mirrors the package layout so each module's unit tests have a fixed location.
    - **Tests:** A smoke test that imports `buildsage`.
    - _Requirements: 26.2, 27.6, 27.7, 28.2, 30.1, 30.2_

  - [x] 1.2 Implement typed settings from environment variables
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 1.1 | **Prereqs:** OD-2 (`pydantic-settings`)
    - **Files:** `src/buildsage/common/settings.py`, `.env.example`
    - **Output:** A `Settings` object covering the GitHub token (secret type, masked repr), base URL, model names, embedding models per RAG, top-k values, `τ_rel` and `τ_conf` per RAG, timeouts, retry limits, size limits, `max_steps`, `max_jobs_per_investigation`, and storage paths. Every field has a documented default.
    - **Done when:** Every configurable value from NFR-27.8 is present. The token never appears in the repr or in serialization.
    - **Tests:** Unit tests for defaults, environment overrides, a masked token, and a missing token.
    - _Requirements: 1.1, 26.1, 27.8, 31.4_

  - [x] 1.3 Implement the shared error hierarchy
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 1.1
    - **Files:** `src/buildsage/common/errors.py`
    - **Output:** A `BuildSageError` base with `code`, safe `message`, `component`, and `retryable`, plus subclasses per boundary (GitHub, LLM, embedding, index, persistence, validation), and conversion to `ErrorInfo`.
    - **Done when:** Every error type named in the design exists. Converting an error to `ErrorInfo` never includes secrets.
    - **Tests:** Unit tests for conversion and the retryable flag.
    - _Requirements: 25.1, 25.7_

  - [x] 1.4 Implement the redactor
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 1.2 | **Prereqs:** OD-16
    - **Files:** `src/buildsage/common/redaction.py`
    - **Output:** A `Redactor` that removes configured secret values exactly and applies token-like patterns (GitHub token prefixes, AWS key IDs, JWT-like strings, secret key-value pairs, private key blocks). It reports a redaction count.
    - **Done when:** Every listed pattern is covered by fixtures. Redaction is idempotent.
    - **Tests:** Unit tests per pattern, including false-positive checks on normal log lines. The cross-sink property is tested in 29.4.
    - _Requirements: 4.7, 26.3_

  - [x] 1.5 Implement logging with context and redaction filters
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 1.2, 1.3, 1.4
    - **Files:** `src/buildsage/common/logging.py`
    - **Output:** A logging configuration function, a context filter (investigation ID, run ID, job ID, component), and a redaction filter on every handler.
    - **Done when:** Records carry context. Secrets are redacted.
    - **Tests:** Unit tests with captured log records.
    - _Requirements: 29.1, 29.2, 29.3, 29.4_

  - [x] 1.6 Add the CI workflow for BuildSage
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 1.1 | **Prereqs:** OD-17
    - **Files:** `.github/workflows/ci.yml`
    - **Output:** On every pull request: lint, type check, and tests excluding the `ollama` and `eval` markers. No network access is needed by the tests.
    - **Done when:** The workflow passes on the skeleton.
    - **Tests:** The CI run itself.
    - _Requirements: 30.10, 30.13, 27.9_

  - [x] 1.7 Add the collaboration files
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 1.1
    - **Files:** `.github/CODEOWNERS`, `.github/pull_request_template.md`, `CONTRIBUTING.md` (branch workflow G-1 to G-8, ownership map, contract change process)
    - **Output:** Ownership enforced by review rules, and the PR checklist.
    - **Done when:** Both developers approve the ownership map.
    - **Tests:** None (documentation).
    - _Requirements: 28.6, 10.9_

- [x] 2. Shared contracts v1

  - [x] 2.1 Define enumerations and the schema version
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 1.1 | **Prereqs:** Q-2, Q-16
    - **Files:** `src/buildsage/contracts/enums.py`, `src/buildsage/contracts/version.py`
    - **Output:** `FailureCategory`, `ClassificationOutcome`, `EpistemicStatus` (three values), `ValidationOutcome`, `CitationRole`, `SourceType`, `RetrievalStatus`, `SupportLevel`, `AgentStatus`, `InvestigationStatus`, `SectionAvailability`, and `SCHEMA_VERSION`.
    - **Done when:** The values match the design's enumeration table exactly. `FailureCategory` contains exactly the five MVP categories.
    - **Tests:** Unit tests checking that the values are stable.
    - _Requirements: 10.3, 17.3, 28.7, 28.10_

  - [x] 2.2 Define the evidence contracts and evidence ID derivation
    - **Owner:** Shared (lead A, reviewer B. A drafts `LogRef` and `CodeRef`, B drafts `KnowledgeRef`. Both approve.) | **Depends on:** 2.1
    - **Files:** `src/buildsage/contracts/evidence.py`
    - **Output:** The `EvidenceReference` tagged union, `EvidenceItem`, `Citation` (with `role` and `observed_excerpt`), and a deterministic `evidence_id` function computed from the canonical reference. All models are frozen and forbid extra fields.
    - **Done when:** The same reference always gives the same ID, and different references give different IDs on the fixtures.
    - **Tests:** Unit tests for ID stability. The round trip is covered by P16 (2.9).
    - _Requirements: 10.2, 10.4, 17.6_

  - [x] 2.3 Define the retrieval contract and the `Retriever` protocol
    - **Owner:** Shared (lead A, reviewer B. A drafts `CodeFilters`, B drafts `KnowledgeFilters`. Both approve.) | **Depends on:** 2.2 | **Prereqs:** OD-5, OD-11 (threshold *fields* only, values come later)
    - **Files:** `src/buildsage/contracts/retrieval.py`
    - **Output:** `RetrievalQuery`, `CodeFilters`, `KnowledgeFilters`, `RetrievalResult` (reference required, relevance from 0 to 1, rank), `RetrievalResponse` (status, results, embedding model, index version, thresholds applied, omitted-without-reference count, error), and the `Retriever` protocol.
    - **Done when:** A result cannot be constructed without a reference. All four status values are present.
    - **Tests:** Unit tests for model validation.
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.6_

  - [x] 2.4 Define the infrastructure protocols
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 2.1, 1.3
    - **Files:** `src/buildsage/contracts/protocols.py`
    - **Output:** The `GitHubClient`, `SourceProvider`, `Embedder` (model name, dimension, batch embedding), and `LLMClient` (structured generation with schema, timeout, and maximum tokens) protocols, with the error types they may raise. Also `CodeLookup` (exact symbol and path lookup that returns a `RetrievalResponse`) and `CodeIndexer` (`ensure_index(repository, commit_sha, source)`), which the Code Investigation Agent (15.x) and the graph adapter (23.7) use.
    - **Done when:** Every external dependency in the design, and every operation one module calls on another, is behind one of these protocols.
    - **Tests:** Type-check only.
    - _Requirements: 1.10, 28.3_

  - [x] 2.5 Define the pipeline contracts
    - **Owner:** Shared (A drafts, B reviews) | **Depends on:** 2.2
    - **Files:** `src/buildsage/contracts/pipeline.py`
    - **Output:** `RepositoryRef` (with validation), `WorkflowRun`, `FailedJob`, `PipelineLog`, `MissingLog`, `LogSegment`, `ProcessedLog`, `FailureClassification`, and `LogFacts`.
    - **Done when:** The fields match the design's schema table.
    - **Tests:** Unit tests for validation rules. The round trip is covered by P16.
    - _Requirements: 2.2, 3.3, 4.3, 5.6_

  - [x] 2.6 Define the agent envelopes and agent input/output contracts
    - **Owner:** Shared (lead B, reviewer A. A drafts the Log Analysis and Code Investigation I/O, B drafts the Knowledge Retrieval and Fix Recommendation I/O.) | **Depends on:** 2.3, 2.5 | **Prereqs:** Q-3
    - **Files:** `src/buildsage/contracts/agents.py`, `src/buildsage/contracts/findings.py`
    - **Output:** `AgentInput[T]`, `AgentOutput[U]`, and `InvestigationFinding`. The I/O models `LogAnalysisInput/Output`, `CodeInvestigationInput/Output`, `CodeLocation`, `KnowledgeRetrievalInput/Output`, `KnowledgeItem`, `FixRecommendationInput/Output`, and `FixRecommendation`. Every optional input of `FixRecommendationInput` may be absent.
    - **Done when:** Developer B can build a complete `FixRecommendationInput` without any Developer A code. Every type that crosses a module, agent, API, or storage boundary is a Pydantic model in `contracts`.
    - **Tests:** Unit tests for optional fields and status constraints.
    - _Requirements: 11.1, 14.1, 14.8, 14.12, 14.14, 28.1_

  - [x] 2.7 Define the synthesis, validation, report, and state contracts
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 2.6 | **Prereqs:** OD-13, Q-10
    - **Files:** `src/buildsage/contracts/synthesis.py`, `src/buildsage/contracts/report.py`, `src/buildsage/contracts/observability.py`
    - **Output:** `SynthesisInput/Output`, `RootCause`, `InsufficientEvidence`, `ValidationSummary`, `StepRecord`, `ErrorInfo`, `InvestigationRequest`, `InvestigationReport` (eight sections, per-job sections, run summary, partial flag, failed components), and a draft of the `InvestigationState` fields.
    - **Done when:** The report has all eight questions as fixed section keys.
    - **Tests:** Unit tests for section completeness rules.
    - _Requirements: 16.2, 17.1, 17.7, 17.10, 20.8_

  - [x] 2.8 Provide shared fakes, stubs, and fixture factories
    - **Owner:** Shared (lead A for `FakeGitHubClient` and `StubCodeRetriever`, lead B for `StubKnowledgeRetriever` and the fixture factories) | **Depends on:** 2.3, 2.4, 2.6, 2.7
    - **Files:** `src/buildsage/contracts/testing/` (`fake_llm.py`, `fake_embedder.py`, `fake_github.py`, `stub_retrievers.py`, `factories.py`), `tests/contracts/strategies.py` (Hypothesis strategies for every contract)
    - **Output:** Scriptable fakes (`FakeLLMClient` modes: valid, invalid JSON, schema-violating, malicious, timeout, unavailable). A deterministic `FakeEmbedder`. Stub retrievers implementing the `Retriever` protocol; `StubCodeRetriever` also implements `CodeLookup` and `CodeIndexer`. Factories for every agent input.
    - **Done when:** Every protocol has a fake, and every contract has a strategy.
    - **Tests:** Self-tests for the fakes.
    - _Requirements: 10.8, 12.12, 13.9, 14.12, 30.3_

  - [x] 2.9 Write the property test for contract serialization round trip
    - **Property 16: Contract serialization round trip**
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 2.7, 2.8
    - **Files:** `tests/contracts/test_roundtrip_property.py`
    - **Done when:** For every contract model, serializing to JSON and parsing back gives an equal instance, over at least 100 examples per model.
    - _Requirements: 10.7_

  - [x] 2.10 Write the shared retrieval contract property suite
    - **Property 11: Retrieval contract invariants**
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 2.8
    - **Files:** `tests/contracts/test_retrieval_contract_property.py`, plus a `retriever_factory` fixture registry
    - **Output:** A parameterized property suite that runs against any registered retriever factory. Initially it runs against both stubs. 10.3 and 13.3 add the real retrievers.
    - **Done when:** It passes on both stubs, with at least 100 examples.
    - _Requirements: 7.2, 7.3, 7.4, 7.5, 7.6, 9.2, 9.3, 9.4, 9.5, 9.6, 10.4, 10.5, 13.2, 13.3, 30.5_

  - [x] 2.11 Write the shared retrieval determinism property suite
    - **Property 12: Retrieval determinism**
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 2.8
    - **Files:** `tests/contracts/test_retrieval_determinism_property.py`
    - **Done when:** Running the same query twice gives identical ranked lists for every registered retriever, with at least 100 examples.
    - _Requirements: 7.8, 9.9_

  - [x] 2.12 Add the import-boundary test
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 1.1
    - **Files:** `tests/contracts/test_import_boundaries.py`
    - **Output:** A static analysis test (using the standard library `ast`) that fails if A packages import B packages or the reverse, or if either imports `orchestration`, `api`, or `ui`.
    - **Done when:** It runs in CI.
    - **Tests:** Self-test with a seeded violation.
    - _Requirements: 6.12, 8.11, 28.4, 28.5_

- [x] 3. Shared LLM client and prompt framing

  - [x] 3.1 Implement the Ollama LLM client
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 1.2, 1.3, 2.4 | **Prereqs:** OD-6
    - **Files:** `src/buildsage/common/llm.py`
    - **Output:** `OllamaLLMClient`, which calls the local chat endpoint with a JSON-schema `format`, timeout, maximum tokens, temperature from settings, and bounded retries for transient and malformed output. It returns a validated Pydantic model or raises a typed error. It also offers a model availability check.
    - **Done when:** It never calls a non-local host by default. Each error maps to a typed error.
    - **Tests:** Unit tests with a mocked HTTP transport (no Ollama needed). An optional `ollama`-marked smoke test.
    - _Requirements: 11.11, 25.2, 25.4, 27.1_

  - [x] 3.2 Implement the prompt framer and context budget
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 1.4, 2.2
    - **Files:** `src/buildsage/common/prompting.py`
    - **Output:** `PromptFramer`. It wraps each untrusted item in a data block with a random per-call boundary token and escapes any boundary text inside the content. It adds the standard "data is not instructions" preamble. It fits evidence into the token budget by priority and records what was dropped. It applies the redactor.
    - **Done when:** Prompts never exceed the configured limit.
    - **Tests:** Unit tests. Property in 3.3.
    - _Requirements: 24.3, 26.4, 26.5_

  - [x] 3.3 Write the property test for prompt framing and context bound
    - **Property 29: Prompt framing and context bound**
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 3.2
    - **Files:** `tests/common/test_prompting_property.py`
    - **Done when:** For generated content, including delimiter imitations and injection text, the content stays inside data blocks and prompt size stays within the limit, with at least 100 examples.
    - _Requirements: 24.3, 26.4_

- [x] 4. Checkpoint: contracts v1 frozen
    - Make sure all tests pass, and ask the user if questions arise.
    - Both developers approve the contracts PR. `SCHEMA_VERSION` = 1.0. Feature branches are created from `develop` (G-1).
    - **Depends on:** 1.5, 1.6, 1.7, 2.9, 2.10, 2.11, 2.12, 3.1, 3.3

### Phase 2: Independent Parallel Development

#### Developer A: Pipeline Intelligence and Code-Aware RAG

- [x] 5. Developer A synthetic dataset preparation (tasks to prepare data, not generated now)

  - [x] 5.1 Prepare the synthetic Java application repository
    - **Owner:** A | **Depends on:** 1.1
    - **Files:** `datasets/dev_a/java_app/` (Maven or Gradle project: `controller/`, `service/`, `repository/`, `model/`, `config/`, `src/test/`), `Dockerfile`, `.github/workflows/ci.yml` (fixture only, never run)
    - **Output:** A small, original order-management application (`OrderService`, `OrderController`, `OrderRepository`, `Customer`, and others) with JUnit tests, including `createOrder_ShouldReturnOrder`.
    - **Done when:** It contains at least one class of each kind, tests for each service, and configuration and container files. It contains no real secrets or company data.
    - **Tests:** 5.5 checks the structure.
    - _Requirements: 30.8_

  - [x] 5.2 Prepare the failure scenarios as source variants
    - **Owner:** A | **Depends on:** 5.1
    - **Files:** `datasets/dev_a/scenarios/<scenario_id>/` (`scenario.yaml` or `.json`, `patch.diff` against the base application, expected-outcome notes)
    - **Output:** At least two scenarios per category (`compilation_build`, `unit_test` including the NullPointerException reference case, `missing_dependency`, `docker_build`, `config_env`), plus ambiguous, unsupported, insufficient-evidence (logs without indicators), multiple-failed-jobs, and prompt-injection-in-code-comment scenarios.
    - **Done when:** Each scenario states its expected category or outcome and the expected relevant code locations.
    - **Tests:** 5.5.
    - _Requirements: 30.8, 30.9_

  - [x] 5.3 Prepare GitHub Actions run, job, and log fixtures
    - **Owner:** A | **Depends on:** 5.2, 2.5
    - **Files:** `datasets/dev_a/github/<scenario_id>/` (`run.json`, `jobs.json`, `logs/<job_id>.txt`), plus error fixtures (404, 403, 429 with reset header, timeout, expired log, empty log, oversized log, binary log)
    - **Output:** Realistic logs (timestamp prefixes, ANSI codes, `##[group]` markers, Maven, Gradle, and Docker output, stack traces), with synthetic fake token strings for redaction tests.
    - **Done when:** The fixtures parse into `WorkflowRun` and `FailedJob`, and every scenario has logs.
    - **Tests:** 5.5.
    - _Requirements: 3.4, 3.5, 3.6, 4.8, 30.9, 30.10_

  - [x] 5.4 Prepare code retrieval queries and expected results
    - **Owner:** A | **Depends on:** 5.2, 2.3
    - **Files:** `datasets/dev_a/retrieval/queries.jsonl`
    - **Output:** Relevant queries with expected locations (path plus line range or symbol), irrelevant queries with `expected: none`, insufficient-evidence queries, queries against relevant and irrelevant files, and duplicate-symbol queries.
    - **Done when:** Every category has at least three relevant queries, and there are at least ten irrelevant queries.
    - **Tests:** 5.5.
    - _Requirements: 21.1, 21.2_

  - [x] 5.5 Add the Developer A dataset validation tests
    - **Owner:** A | **Depends on:** 5.3, 5.4
    - **Files:** `tests/datasets/test_dev_a_dataset.py`
    - **Done when:** Every fixture loads into the contracts. Every expected location exists in the Java application. No real secrets are present (pattern scan).
    - **Tests:** This task is the test.
    - _Requirements: 30.8_

- [x] 6. GitHub integration (Developer A)

  - [x] 6.1 Implement the read-only GitHub REST client
    - **Owner:** A | **Depends on:** 4 | **Prereqs:** OD-2 (`httpx`), Q-11
    - **Files:** `src/buildsage/pipeline/github/client.py`, `src/buildsage/pipeline/github/errors.py`
    - **Output:** An `HttpGitHubClient` implementing the `GitHubClient` protocol with GET only, a configurable base URL, bearer authentication from settings, timeouts, retries with backoff for transient errors, rate-limit header handling, and error mapping to typed errors.
    - **Done when:** The client has no non-GET method. The Authorization header never appears in errors or logs.
    - **Tests:** Unit tests with a mocked transport for 200, 404, 403, 429, 5xx, and timeout. A test that the token is absent from exceptions.
    - _Requirements: 1.1, 1.2, 1.5, 1.6, 1.7, 1.8, 1.9, 26.7_

  - [x] 6.2 Implement the pre-request repository and run identifier guard
    - **Owner:** A | **Depends on:** 4
    - **Files:** `src/buildsage/pipeline/github/identifiers.py`
    - **Output:** A guard used by every collector entry point. It parses user input into the `RepositoryRef` defined in 2.5 (the grammar itself lives in the contract and is not duplicated here) and validates run and job IDs as positive integers, before any request is built.
    - **Done when:** Malformed input raises a validation error, and no request is attempted. This task does not edit `contracts/`. A grammar change goes through a contract PR (G-6).
    - **Tests:** Unit tests. Property in 6.3.
    - _Requirements: 1.3, 1.4, 26.8_

  - [x] 6.3 Write the property test for repository identifier validation
    - **Property 1: Repository identifier validation**
    - **Owner:** A | **Depends on:** 6.1, 6.2
    - **Files:** `tests/pipeline/github/test_identifier_property.py`
    - **Done when:** At least 100 generated strings are accepted exactly when they match the grammar, and the fake transport records zero calls for rejected ones.
    - _Requirements: 1.3, 1.4, 26.8_

  - [x] 6.4 Implement the workflow run collector
    - **Owner:** A | **Depends on:** 6.1
    - **Files:** `src/buildsage/pipeline/github/runs.py`
    - **Output:** `list_failed_runs(repo, limit)` and `get_run(repo, run_id)` mapped to `WorkflowRun`, plus a `RunNotFailedError` check.
    - **Done when:** An empty repository gives an empty list. An unknown run raises `NotFoundError`. A non-failed run is rejected with its conclusion.
    - **Tests:** Unit tests with `FakeGitHubClient` and the 5.3 fixtures.
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7_

  - [x] 6.5 Write the property test for failed-run filtering and bounds
    - **Property 3: Failed-run filtering and bounds**
    - **Owner:** A | **Depends on:** 6.4
    - **Files:** `tests/pipeline/github/test_runs_property.py`
    - **Done when:** For at least 100 generated run lists and limits, the output is the failed subset in order and never longer than the limit.
    - _Requirements: 2.1, 2.7_

  - [x] 6.6 Implement the job and log collector
    - **Owner:** A | **Depends on:** 6.1, 5.3 | **Prereqs:** OD-12, Q-12
    - **Files:** `src/buildsage/pipeline/github/jobs.py`, `src/buildsage/pipeline/github/logs.py`
    - **Output:** Failed jobs with failed steps. Raw logs streamed to a caller-provided sink with SHA-256, size, and the truncation strategy (head and tail windows beyond the cap). `MissingLog` records. Evidence items for the raw log handles. Collection continues after per-job failures.
    - **Done when:** Bytes are unmodified. All failed jobs are returned. Missing logs are recorded with a reason.
    - **Tests:** Unit tests per fixture (expired, empty, oversized, multiple jobs).
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8_

  - [x] 6.7 Write the property test for job collection completeness under missing logs
    - **Property 4: Job collection completeness under missing logs**
    - **Owner:** A | **Depends on:** 6.6, 8.2
    - **Files:** `tests/pipeline/github/test_collection_property.py`
    - **Done when:** For at least 100 generated job sets and missing-log subsets, every failed job is returned, missing logs are recorded, other logs keep identical bytes and hash, and exactly one classification is produced per failed job.
    - _Requirements: 3.3, 3.4, 3.8, 5.10_

- [x] 7. Log preprocessing (Developer A)

  - [x] 7.1 Implement log normalization
    - **Owner:** A | **Depends on:** 4
    - **Files:** `src/buildsage/pipeline/logs/normalize.py`
    - **Output:** A streaming normalizer that converts CRLF and CR line endings to LF, strips ANSI escape sequences, removes GitHub timestamp prefixes, decodes UTF-8 with replacement characters, and keeps a mapping from normalized lines to original lines.
    - **Done when:** It is idempotent and works line by line, so memory stays bounded.
    - **Tests:** Unit tests. Property in 7.4.
    - _Requirements: 4.1, 4.6, 4.9_

  - [x] 7.2 Implement the error pattern library and segmenter
    - **Owner:** A | **Depends on:** 7.1
    - **Files:** `src/buildsage/pipeline/logs/patterns.py` (data-driven patterns for Java, Maven, Gradle, JUnit, Docker, environment and configuration, and generic errors), `src/buildsage/pipeline/logs/segmenter.py`
    - **Output:** Detection of error lines, windowing that keeps stack traces contiguous (`at`, `Caused by:`, `... N more`), and step attribution from group markers.
    - **Done when:** Every error line in the 5.3 fixtures is captured.
    - **Tests:** Fixture-based unit tests. Properties in 7.6.
    - _Requirements: 4.2, 4.4, 4.5_

  - [x] 7.3 Implement segment evidence items with references and redaction
    - **Owner:** A | **Depends on:** 7.2, 1.4
    - **Files:** `src/buildsage/pipeline/logs/processor.py`
    - **Output:** A `ProcessedLog` with `LogSegment`s (job, step, original line range, redacted text, kind, matched rules) and an `EvidenceItem` for each segment. The status is `no_segments` with a reason for empty, binary, or malformed logs.
    - **Done when:** Every segment resolves back to its raw lines. The original raw log stays retrievable through the `PipelineLog` handle.
    - **Tests:** Unit tests. Property in 7.5.
    - _Requirements: 4.3, 4.7, 4.8, 4.10_

  - [x] 7.4 Write the property test for normalization idempotence and determinism
    - **Property 5: Normalization idempotence and determinism**
    - **Owner:** A | **Depends on:** 7.1
    - **Files:** `tests/pipeline/logs/test_normalize_property.py`
    - **Done when:** For at least 100 generated raw logs, the normalized output has no ANSI codes or prefixes, normalizing it again changes nothing, and two runs give identical output.
    - _Requirements: 4.1, 4.6_

  - [x] 7.5 Write the property test for log segment reference round trip
    - **Property 6: Log segment reference round trip**
    - **Owner:** A | **Depends on:** 7.3
    - **Files:** `tests/pipeline/logs/test_segment_roundtrip_property.py`
    - **Done when:** For at least 100 generated logs, re-reading each segment's line range from the raw log and normalizing and redacting it gives exactly the segment text.
    - _Requirements: 4.3, 4.10_

  - [x] 7.6 Write the property test for error-line retention and stack-trace contiguity
    - **Property 7: Error-line retention and stack-trace contiguity**
    - **Owner:** A | **Depends on:** 7.2
    - **Files:** `tests/pipeline/logs/test_retention_property.py`
    - **Done when:** For at least 100 generated logs with embedded errors and traces in noise, every error line is in a segment and every trace sits entirely in one segment.
    - _Requirements: 4.2, 4.4, 4.5_

  - [x] 7.7 Add the edge-case and memory tests for preprocessing
    - **Owner:** A | **Depends on:** 7.3, 5.3
    - **Files:** `tests/pipeline/logs/test_edge_cases.py`
    - **Done when:** Empty, binary, undecodable, and oversized logs are handled without unhandled exceptions. Peak memory measured with `tracemalloc` stays below a configurable bound for a large generated log.
    - **Tests:** This task is the test.
    - _Requirements: 4.8, 4.9, 24.4, 26.9_

- [x] 8. Failure classification (Developer A)

  - [x] 8.1 Implement the classification rule table
    - **Owner:** A | **Depends on:** 4, 5.3
    - **Files:** `src/buildsage/pipeline/classification/rules.py`
    - **Output:** Data-driven rules (category, pattern, weight, role) for the five categories, plus generic failure indicators.
    - **Done when:** Each category has rules covering the 5.2 scenarios. A future category could be added by registering new rules, without changing the existing ones.
    - **Tests:** Unit tests per rule.
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 28.9_

  - [x] 8.2 Implement the classifier outcome logic
    - **Owner:** A | **Depends on:** 8.1, 7.3 | **Prereqs:** Q-2, OD-18
    - **Files:** `src/buildsage/pipeline/classification/classifier.py`
    - **Output:** Per-job `FailureClassification` with the outcome (`classified`, `ambiguous` with candidates, `unsupported`, or `unclassified`), a support level from weights and the dominance margin (margin configurable), a rationale, and evidence IDs. Rules only by default.
    - **Done when:** Each job is classified separately, and no category is forced when evidence is ambiguous.
    - **Tests:** Fixture tests for every scenario, including ambiguous, unsupported, and no indicators. Property in 8.4.
    - _Requirements: 5.6, 5.7, 5.8, 5.9, 5.10, 5.11_

  - [ ]* 8.3 Add the optional LLM tie-break behind a feature flag
    - **Owner:** A | **Depends on:** 8.2, 3.1 | **Prereqs:** Q-1 (only if approved)
    - **Files:** `src/buildsage/pipeline/classification/llm_tiebreak.py`
    - **Output:** Narrows ambiguous candidates only. It cannot add a category. Invalid output is discarded.
    - **Done when:** It is disabled by default, and the flag is documented.
    - **Tests:** `FakeLLMClient` tests: valid narrowing, invalid output, and an attempt to add a category.
    - _Requirements: 5.11, 5.12_

  - [x] 8.4 Write the property test for indicator-based classification
    - **Property 8: Indicator-based classification**
    - **Owner:** A | **Depends on:** 8.2
    - **Files:** `tests/pipeline/classification/test_classifier_property.py`
    - **Done when:** For at least 100 generated segment sets: a single-category indicator set gives `classified` with that category, multiple categories give `ambiguous` with a candidate superset, no indicators give `unclassified`, and every evidence ID refers to an input segment.
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.9_

- [x] 9. Code-Aware RAG ingestion and indexing (Developer A)

  - [x] 9.1 Implement the local directory source provider
    - **Owner:** A | **Depends on:** 4, 5.1
    - **Files:** `src/buildsage/code_rag/sources/local.py`
    - **Output:** A `LocalDirectorySource` that yields files with relative paths for a repository and SHA label. It is read-only and skips symlinks.
    - **Done when:** It serves the 5.1 application and the scenario variants.
    - **Tests:** Unit tests.
    - _Requirements: 6.1, 6.11_

  - [x] 9.2 Implement the GitHub archive source provider
    - **Owner:** A | **Depends on:** 9.1, 6.1 | **Prereqs:** OD-19
    - **Files:** `src/buildsage/code_rag/sources/github_archive.py`
    - **Output:** Downloads the repository archive at the SHA through `GitHubClient` and extracts it into the source cache, with path-traversal rejection, symlink skipping, and size and file-count limits. Never runs anything.
    - **Done when:** Malicious archive fixtures (`../` paths, absolute paths, symlinks, oversized) are rejected safely.
    - **Tests:** Unit tests with generated tar fixtures.
    - _Requirements: 6.1, 6.11, 26.7, 26.9_

  - [x] 9.3 Implement the file filter
    - **Owner:** A | **Depends on:** 9.1 | **Prereqs:** OD-8
    - **Files:** `src/buildsage/code_rag/filtering.py`
    - **Output:** Include rules for extensions and names (Java, build, configuration, container, and workflow files). Skips binary files (null-byte check) and files over the size limit, and records skipped files with reasons.
    - **Done when:** Every skipped file is reported.
    - **Tests:** Unit tests.
    - _Requirements: 6.10, 12.5_

  - [x] 9.4 Implement the Java structure extractor
    - **Owner:** A | **Depends on:** 9.3 | **Prereqs:** OD-9 (parser dependency approval)
    - **Files:** `src/buildsage/code_rag/structure/java.py`
    - **Output:** Classes, interfaces, enums, methods, constructors, and fields with names, signatures, and line ranges. Test detection by annotation, path, and naming. A typed parse failure triggers the fallback.
    - **Done when:** All classes and tests in the 5.1 application are identified with correct line ranges.
    - **Tests:** Fixture unit tests, including a syntax-error file.
    - _Requirements: 6.2_

  - [x] 9.5 Implement the structural, configuration, and fallback chunkers
    - **Owner:** A | **Depends on:** 9.4
    - **Files:** `src/buildsage/code_rag/chunking.py`
    - **Output:** Method and constructor chunks, class-summary chunks, long-method splitting with signature headers, block chunking for POM, Gradle, Dockerfile, YAML, and properties files, and bounded line-window fallback chunks marked `fallback`.
    - **Done when:** Each chunk's text equals the file lines in its range, and the size limits are respected.
    - **Tests:** Unit tests. Property in 9.6.
    - _Requirements: 6.3, 6.4_

  - [x] 9.6 Write the property test for code chunk round trip
    - **Property 9: Code chunk round trip**
    - **Owner:** A | **Depends on:** 9.5
    - **Files:** `tests/code_rag/test_chunking_property.py`
    - **Done when:** For at least 100 generated source files (valid and invalid Java, configuration files), line ranges are within bounds, chunk text equals the file lines, and fallback chunks stay within the maximum size.
    - _Requirements: 6.3, 6.4_

  - [x] 9.7 Implement the code metadata builder and chunk IDs
    - **Owner:** A | **Depends on:** 9.5
    - **Files:** `src/buildsage/code_rag/metadata.py`
    - **Output:** Deterministic `chunk_id`, and the repository, SHA, path, language, kind, class, method, signature, lines, `is_test`, embedding model, and index version fields. Embedding text is the header followed by the code.
    - **Done when:** IDs are stable across runs.
    - **Tests:** Unit tests.
    - _Requirements: 6.3, 6.5, 6.7_

  - [x] 9.8 Implement the code embedder adapter
    - **Owner:** A | **Depends on:** 4 | **Prereqs:** OD-7
    - **Files:** `src/buildsage/code_rag/embedding.py`
    - **Output:** A Sentence Transformers adapter implementing `Embedder`: CPU device, batch size from settings, lazy model loading, `EmbeddingUnavailableError` on load failure, and `trust_remote_code` off unless explicitly approved.
    - **Done when:** It reports the model name and dimension.
    - **Tests:** Unit tests with a monkeypatched model. An optional `slow` test with the real model.
    - _Requirements: 6.5, 6.9, 24.5, 27.2, 27.4_

  - [x] 9.9 Implement the ChromaDB code index
    - **Owner:** A | **Depends on:** 9.7, 9.8 | **Prereqs:** collection strategy (design recommends one collection per repository and SHA)
    - **Files:** `src/buildsage/code_rag/index.py`, `src/buildsage/code_rag/indexer.py`
    - **Output:** A persistent client at the code store path, a cosine-space collection, collection metadata (model, index version, complete flag), staging then completion so there is never a silent partial index, model-mismatch detection that reports a re-index requirement, missing or corrupt detection, and `ensure_index(repo, sha, source)`.
    - **Done when:** An embedding failure leaves no index marked complete. A model mismatch is reported.
    - **Tests:** Integration tests in a temporary directory with `FakeEmbedder`.
    - _Requirements: 6.5, 6.6, 6.7, 6.8, 6.9, 7.7, 25.5_

  - [x] 9.10 Write the property test for code index isolation
    - **Property 10: Code index isolation**
    - **Owner:** A | **Depends on:** 9.9
    - **Files:** `tests/code_rag/test_index_isolation_property.py`
    - **Done when:** For at least 100 generated pairs of snapshots, results of scoped queries carry only the queried repository and SHA.
    - _Requirements: 6.7_

- [x] 10. Code-aware retrieval and evaluation (Developer A)

  - [x] 10.1 Implement the semantic code retriever
    - **Owner:** A | **Depends on:** 9.9 | **Prereqs:** OD-11 (threshold values)
    - **Files:** `src/buildsage/code_rag/retriever.py`
    - **Output:** A `CodeRetriever.retrieve` that implements the `Retriever` protocol: relevance computed as 1 minus the cosine distance, `τ_rel` and `τ_conf`, top-k, filters (`is_test`, kind, path prefix), status computation, omission of results without a reference, and a deterministic tie-break. Results carry a `CodeRef` with path and line range.
    - **Done when:** The response fully matches the contract.
    - **Tests:** Unit and integration tests.
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.8, 7.9_

  - [x] 10.2 Implement the exact symbol and path lookup
    - **Owner:** A | **Depends on:** 9.9
    - **Files:** `src/buildsage/code_rag/retriever.py`
    - **Output:** Lookup by class, method, or path (optionally with a line) through metadata filters, returning contract results with relevance 1.0 and `match=exact`.
    - **Done when:** Every stack-frame location from the fixtures resolves, or is reported as not found.
    - **Tests:** Unit tests.
    - _Requirements: 12.1, 12.8_

  - [x] 10.3 Register the code retriever in the shared contract suites
    - **Owner:** A | **Depends on:** 10.1, 10.2, 2.10, 2.11
    - **Files:** `tests/code_rag/contract_registration.py` (retriever factory registration)
    - **Done when:** P11 and P12 pass for the real `CodeRetriever` with `FakeEmbedder` (integration point I-1).
    - **Tests:** The P11 and P12 suites.
    - _Requirements: 10.10, 7.2, 7.8_

  - [x] 10.4 Implement the code retrieval evaluation harness
    - **Owner:** A | **Depends on:** 10.1, 5.4 | **Prereqs:** OD-11
    - **Files:** `evaluation/code_rag/run_eval.py`, `evaluation/code_rag/metrics.py`
    - **Output:** A runnable harness (marked `eval`) that indexes `datasets/dev_a`, runs the queries, matches by line overlap, and reports Recall@k, Precision@k, MRR, and the irrelevant-query false-positive rate (the final set comes from OD-11). It writes JSON with the configuration.
    - **Done when:** It runs offline with no Knowledge RAG code, separately from the unit suite.
    - **Tests:** Unit tests for the metric functions.
    - _Requirements: 21.1, 21.2, 21.3, 21.4, 21.5, 21.6, 30.12_

  - [x] 10.5 Run the code retrieval baseline and model comparison
    - **Owner:** A | **Depends on:** 10.4 | **Prereqs:** OD-7
    - **Files:** `evaluation/results/code_rag/<timestamp>.json`, `evaluation/code_rag/README.md`
    - **Output:** Baseline results for the candidate models and a proposal for `τ_rel` and `τ_conf` for approval.
    - **Done when:** The results are recorded and the threshold proposal is documented as pending approval.
    - **Tests:** None (an evaluation run).
    - _Requirements: 21.3, 21.4_

#### Developer B: Knowledge RAG and Recommendation Intelligence

- [x] 11. Developer B synthetic dataset preparation (tasks to prepare data, not generated now)

  - [x] 11.1 Specify the knowledge document and incident format
    - **Owner:** B | **Depends on:** 1.1 | **Prereqs:** Q-8
    - **Files:** `knowledge_base/FORMAT.md`
    - **Output:** Front-matter fields (`doc_id`, `title`, `doc_type`, `categories`, `version`, `error_signatures`, `status`), guide section conventions, and incident sections (Symptoms, Error Signature, Root Cause, Fix, Verification, Notes).
    - **Done when:** Approved by both developers, because the format affects contract 2.3 metadata.
    - **Tests:** None.
    - _Requirements: 8.2, 8.5_

  - [x] 11.2 Prepare the original troubleshooting guides
    - **Owner:** B | **Depends on:** 11.1
    - **Files:** `knowledge_base/guides/*.md`
    - **Output:** Original guides for all five categories. Each has several causes, fixes, and verification procedures for similar errors, including overlapping, conflicting, incomplete, irrelevant, and deprecated documents. A separate `knowledge_base/invalid/` holds documents with missing metadata and duplicate IDs, used for validation tests.
    - **Done when:** Each category has at least three guides, and there is at least one conflicting pair per category.
    - **Tests:** 11.7.
    - _Requirements: 22.5, 30.9_

  - [x] 11.3 Prepare the synthetic previous incident records
    - **Owner:** B | **Depends on:** 11.1
    - **Files:** `knowledge_base/incidents/*.md`
    - **Output:** Incidents for all five categories, including the null-customer `createOrder` incident, incidents with the same error signature but different causes, duplicate-information incidents, and incidents with prompt-injection text.
    - **Done when:** Each category has at least three incidents.
    - **Tests:** 11.7.
    - _Requirements: 22.5, 30.9, 8.9_

  - [x] 11.4 Prepare the knowledge retrieval queries and expected results
    - **Owner:** B | **Depends on:** 11.2, 11.3
    - **Files:** `datasets/dev_b/retrieval/queries.jsonl`
    - **Output:** Queries with expected relevant `doc_id`s and expected irrelevant `doc_id`s, empty-result queries, insufficient-evidence queries, duplicate and conflicting cases, and missing-metadata cases.
    - **Done when:** Every category has at least three relevant queries, and there are at least ten irrelevant or empty queries.
    - **Tests:** 11.7.
    - _Requirements: 22.1, 22.2_

  - [x] 11.5 Prepare the mock upstream investigation outputs
    - **Owner:** B | **Depends on:** 2.7
    - **Files:** `datasets/dev_b/mocks/` (`classification_*.json`, `log_facts_*.json`, `log_analysis_*.json`, `code_investigation_*.json`, `synthesis_*.json`)
    - **Output:** Schema-conforming mock findings for every category, with matching evidence-registry views. Built only from the frozen contracts, not from Developer A code.
    - **Done when:** Every file parses into its contract model.
    - **Tests:** 11.7.
    - _Requirements: 14.12, 13.9_

  - [x] 11.6 Prepare the recommendation evaluation scenarios
    - **Owner:** B | **Depends on:** 11.5, 11.2, 11.3
    - **Files:** `datasets/dev_b/recommendations/<scenario_id>.json`
    - **Output:** `FixRecommendationInput` fixtures with expected properties: all inputs present; each optional input absent; conflicting knowledge; insufficient evidence; an unsupported category; a malicious document; plus expected fix themes and the citations that must or must not appear.
    - **Done when:** Every category has at least two scenarios, plus the edge scenarios listed.
    - **Tests:** 11.7.
    - _Requirements: 22.4, 14.7, 14.8, 14.9_

  - [x] 11.7 Add the Developer B dataset validation tests
    - **Owner:** B | **Depends on:** 11.4, 11.6
    - **Files:** `tests/datasets/test_dev_b_dataset.py`
    - **Done when:** The documents in `guides/` and `incidents/` pass the format checks. The documents in `invalid/` fail for their stated reason. The expected IDs exist. The mocks and scenarios parse. No real secrets are present.
    - **Tests:** This task is the test.
    - _Requirements: 30.8_

- [x] 12. Knowledge ingestion and indexing (Developer B)

  - [x] 12.1 Implement the corpus loader
    - **Owner:** B | **Depends on:** 4, 11.2, 11.3
    - **Files:** `src/buildsage/knowledge_rag/loader.py`
    - **Output:** Reads the configured local directory and parses front matter and body (parser per Q-8). No network access.
    - **Done when:** It loads every file in `knowledge_base/`.
    - **Tests:** Unit tests.
    - _Requirements: 8.1_

  - [x] 12.2 Implement the document validator
    - **Owner:** B | **Depends on:** 12.1
    - **Files:** `src/buildsage/knowledge_rag/validation.py`
    - **Output:** Checks required metadata, value domains, and size bounds. Rejects with a reason and continues. Rejects duplicate `doc_id`s after the first one seen. Produces an `IngestionReport`.
    - **Done when:** Each document in `knowledge_base/invalid/` is rejected for its stated reason.
    - **Tests:** Unit tests. Property in 12.3.
    - _Requirements: 8.2, 8.3, 8.4_

  - [x] 12.3 Write the property test for knowledge document validation
    - **Property 13: Knowledge document validation**
    - **Owner:** B | **Depends on:** 12.2
    - **Files:** `tests/knowledge_rag/test_validation_property.py`
    - **Done when:** For at least 100 generated batches, a document is accepted exactly when its metadata is complete and its ID is not an earlier duplicate. Every rejection has a reason, and valid documents are unaffected by invalid ones.
    - _Requirements: 8.2, 8.3, 8.4_

  - [x] 12.4 Implement document preprocessing and the section chunker
    - **Owner:** B | **Depends on:** 12.1
    - **Files:** `src/buildsage/knowledge_rag/chunking.py`
    - **Output:** Markdown normalization. Guides chunked by heading hierarchy with the heading path. Incidents chunked by field group. Long sections split at paragraph boundaries within the model's limit.
    - **Done when:** Every chunk keeps its `doc_id` and section path.
    - **Tests:** Unit tests. Property in 13.2.
    - _Requirements: 8.5_

  - [x] 12.5 Implement the knowledge metadata builder
    - **Owner:** B | **Depends on:** 12.4
    - **Files:** `src/buildsage/knowledge_rag/metadata.py`
    - **Output:** Deterministic `chunk_id` from the document ID, section path, and part. Fields for `doc_id`, title, `doc_type`, per-category boolean keys, section, version, embedding model, and content hash. Embedding text is the title, section path, and section text.
    - **Done when:** IDs are stable across runs.
    - **Tests:** Unit tests.
    - _Requirements: 8.5, 8.6_

  - [x] 12.6 Implement the knowledge embedder adapter
    - **Owner:** B | **Depends on:** 4 | **Prereqs:** OD-7
    - **Files:** `src/buildsage/knowledge_rag/embedding.py`
    - **Output:** A Sentence Transformers adapter implementing `Embedder`, configured separately from the code adapter: CPU device, batching, `EmbeddingUnavailableError` on failure.
    - **Done when:** It reports the model name and dimension.
    - **Tests:** Unit tests with a monkeypatched model.
    - _Requirements: 8.6, 8.10, 24.5, 27.2, 27.4_

  - [x] 12.7 Implement the ChromaDB knowledge index
    - **Owner:** B | **Depends on:** 12.2, 12.5, 12.6 | **Prereqs:** collection strategy (design recommends one collection)
    - **Files:** `src/buildsage/knowledge_rag/index.py`, `src/buildsage/knowledge_rag/ingest.py`
    - **Output:** A persistent client at the knowledge store path, a cosine-space collection, upsert by `chunk_id`, deletion of stale chunks for re-ingested documents, model metadata and mismatch detection, missing or corrupt detection, and no partial index on embedding failure.
    - **Done when:** Re-ingest creates no duplicates.
    - **Tests:** Integration tests in a temporary directory with `FakeEmbedder`.
    - _Requirements: 8.7, 8.8, 8.10, 9.8, 25.5_

  - [x] 12.8 Write the property test for knowledge ingestion idempotence
    - **Property 14: Knowledge ingestion idempotence**
    - **Owner:** B | **Depends on:** 12.7
    - **Files:** `tests/knowledge_rag/test_ingest_idempotence_property.py`
    - **Done when:** For at least 100 generated corpora, ingesting twice gives the same chunk IDs, contents, and metadata as ingesting once.
    - _Requirements: 8.8_

  - [x] 12.9 Add the knowledge ingestion command
    - **Owner:** B | **Depends on:** 12.7 | **Prereqs:** Q-13
    - **Files:** `src/buildsage/knowledge_rag/cli.py` only. Run as `python -m buildsage.knowledge_rag.cli`, so B does not edit the shared `pyproject.toml`. A console-script entry can be added later in a shared PR.
    - **Output:** A manual, idempotent ingestion command that prints the `IngestionReport`.
    - **Done when:** It runs offline on `knowledge_base/`.
    - **Tests:** CLI test with a temporary store.
    - _Requirements: 8.1, 8.3_

- [x] 13. Knowledge retrieval and evaluation (Developer B)

  - [x] 13.1 Implement the knowledge retriever with relevance filtering
    - **Owner:** B | **Depends on:** 12.7 | **Prereqs:** OD-11
    - **Files:** `src/buildsage/knowledge_rag/retriever.py`
    - **Output:** A `KnowledgeRetriever.retrieve` that implements the `Retriever` protocol: relevance from 0 to 1, `τ_rel` and `τ_conf`, top-k, category, `doc_type`, and deprecated filters, status computation, a `KnowledgeRef` (doc ID, section, version) on every result, no merging across documents, and a deterministic tie-break.
    - **Done when:** The response fully matches the contract.
    - **Tests:** Unit and integration tests.
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.9_

  - [x] 13.2 Write the property test for knowledge chunk provenance
    - **Property 15: Knowledge chunk provenance**
    - **Owner:** B | **Depends on:** 13.1, 12.4
    - **Files:** `tests/knowledge_rag/test_provenance_property.py`
    - **Done when:** For at least 100 generated documents, each chunk's section contains the chunk text, and each retrieval result maps to exactly one document.
    - _Requirements: 8.5, 9.7, 10.6_

  - [x] 13.3 Register the knowledge retriever in the shared contract suites
    - **Owner:** B | **Depends on:** 13.1, 2.10, 2.11
    - **Files:** `tests/knowledge_rag/contract_registration.py`
    - **Done when:** P11 and P12 pass for the real `KnowledgeRetriever` with `FakeEmbedder` (integration point I-1).
    - **Tests:** The P11 and P12 suites.
    - _Requirements: 10.10, 9.2, 9.9_

  - [x] 13.4 Implement the knowledge retrieval evaluation harness
    - **Owner:** B | **Depends on:** 13.1, 11.4 | **Prereqs:** OD-11
    - **Files:** `evaluation/knowledge_rag/run_eval.py`, `evaluation/knowledge_rag/metrics.py`
    - **Output:** A harness (marked `eval`) that ingests into a temporary store and reports document-level Recall@k, Precision@k, MRR, the expected-irrelevant leakage rate, empty-result correctness, and results for conflicting, duplicate, incomplete, and missing-metadata documents. It writes JSON with the configuration.
    - **Done when:** It runs offline with no Code-Aware RAG code, separately from the unit suite.
    - **Tests:** Unit tests for the metrics.
    - _Requirements: 22.1, 22.2, 22.3, 22.5, 22.6, 22.7, 22.8, 30.12_

  - [x] 13.5 Run the knowledge retrieval baseline and model comparison
    - **Owner:** B | **Depends on:** 13.4 | **Prereqs:** OD-7
    - **Files:** `evaluation/results/knowledge_rag/<timestamp>.json`, `evaluation/knowledge_rag/README.md`
    - **Output:** Baseline results and a proposal for `τ_rel` and `τ_conf` for approval.
    - **Done when:** The results are recorded and the proposal is marked pending approval.
    - **Tests:** None (an evaluation run).
    - _Requirements: 22.3, 22.6_

### Phase 3: Agent Development

- [x] 14. Log Analysis Agent (Developer A)

  - [x] 14.1 Implement deterministic preparation and `LogFacts` extraction
    - **Owner:** A | **Depends on:** 4, 5.3
    - **Files:** `src/buildsage/agents/log_analysis/prepare.py`
    - **Output:** Segment selection by rule weight within the context budget. Regex extraction of the exception type and message, failing test, stack frames (file, line, method), missing artifact and version, Docker instruction or stage, and variable or property name. Deterministic `Confirmed_Observation` findings for exact rule matches, with excerpts.
    - **Done when:** Every category fixture yields the expected `LogFacts`.
    - **Tests:** Fixture unit tests per category.
    - _Requirements: 11.3, 11.4, 11.5, 11.6, 11.7, 11.8_

  - [x] 14.2 Implement the LLM call, guard, and degraded fallback
    - **Owner:** A | **Depends on:** 14.1, 3.1, 3.2 | **Prereqs:** OD-6
    - **Files:** `src/buildsage/agents/log_analysis/agent.py`, `src/buildsage/agents/log_analysis/prompts/v1.md`
    - **Output:** A structured LLM call through `PromptFramer`. A guard that enforces the citation whitelist, the excerpt requirement for observations, at least one citation per finding, interpretations labeled as hypothesis or possibility, and missing information listed. `degraded` output with deterministic findings when the LLM fails, and `failed` only when even that fails.
    - **Done when:** The output is always a valid `AgentOutput[LogAnalysisOutput]`.
    - **Tests:** `FakeLLMClient` modes. Totality is covered by P17 (18.1).
    - _Requirements: 11.1, 11.2, 11.8, 11.9, 11.10, 11.11, 11.12_

  - [x] 14.3 Add category behaviour tests for the Log Analysis Agent
    - **Owner:** A | **Depends on:** 14.2
    - **Files:** `tests/agents/log_analysis/test_categories.py`
    - **Done when:** For each of the five categories, plus insufficient-information cases, the findings contain the expected facts and statuses, using scripted LLM responses.
    - **Tests:** This task is the test.
    - _Requirements: 11.3, 11.4, 11.5, 11.6, 11.7, 11.10_

- [x] 15. Code Investigation Agent (Developer A)

  - [x] 15.1 Implement the Code Retrieval Component
    - **Owner:** A (pending Q-9) | **Depends on:** 4
    - **Files:** `src/buildsage/agents/code_investigation/retrieval.py`
    - **Output:** Query building from `LogFacts`: symbol and path lookups first, then semantic queries split by `is_test`, then category-specific queries for build, dependency, container, and configuration files. Deduplication by chunk and evidence items for the results. It works against any `Retriever` plus `CodeLookup` (both from 2.3 and 2.4).
    - **Done when:** It works with `StubCodeRetriever`.
    - **Tests:** Unit tests with the stub.
    - _Requirements: 12.1, 12.2, 12.5_

  - [x] 15.2 Implement the Code Investigation Agent
    - **Owner:** A | **Depends on:** 15.1, 3.1, 3.2
    - **Files:** `src/buildsage/agents/code_investigation/agent.py`, `src/buildsage/agents/code_investigation/prompts/v1.md`
    - **Output:** Relevant locations, test-to-subject and caller relationships with citations, findings (code facts as observations with excerpts, links as hypotheses or possibilities), mismatches for log locations missing from the index, a "no relevant code" finding, `failed` on retriever or index errors, and a `CodeIndexer.ensure_index` call before retrieval. Read-only.
    - **Done when:** The output is always a valid `AgentOutput[CodeInvestigationOutput]`.
    - **Tests:** `FakeLLMClient` combined with `StubCodeRetriever`.
    - _Requirements: 12.3, 12.4, 12.6, 12.7, 12.8, 12.9, 12.10, 12.11_

  - [x] 15.3 Add behaviour tests for the Code Investigation Agent with stubs
    - **Owner:** A | **Depends on:** 15.2, 5.4
    - **Files:** `tests/agents/code_investigation/test_agent_stub.py`
    - **Done when:** These scenarios pass: the reference NullPointerException case, each category, a missing location, empty retrieval, low confidence, and a retriever error. No Knowledge RAG code is involved.
    - **Tests:** This task is the test.
    - _Requirements: 12.8, 12.9, 12.10, 12.12_

  - [x] 15.4 Add behaviour tests for the Code Investigation Agent with the real Code-Aware RAG
    - **Owner:** A | **Depends on:** 15.3, 10.3
    - **Files:** `tests/agents/code_investigation/test_agent_real_rag.py`
    - **Done when:** The expected locations for the 5.2 scenarios are found with the real index (`FakeEmbedder` in CI, the real model under the `slow` marker).
    - **Tests:** This task is the test.
    - _Requirements: 12.1, 12.3, 12.4_

- [x] 16. Knowledge Retrieval Agent (Developer B)

  - [x] 16.1 Implement query templates and per-type queries
    - **Owner:** B | **Depends on:** 4, 11.5
    - **Files:** `src/buildsage/agents/knowledge_retrieval/queries.py`
    - **Output:** Category templates built from `LogFacts`, separate guide and incident queries with the category filter (per candidate for ambiguous outcomes), error signatures included verbatim, and evidence items for the results.
    - **Done when:** It works with `StubKnowledgeRetriever` and the 11.5 mocks.
    - **Tests:** Unit tests.
    - _Requirements: 13.1, 13.3_

  - [x] 16.2 Implement cause grouping, conflict detection, and scoped findings
    - **Owner:** B | **Depends on:** 16.1, 3.1, 3.2
    - **Files:** `src/buildsage/agents/knowledge_retrieval/agent.py`, `src/buildsage/agents/knowledge_retrieval/prompts/v1.md`
    - **Output:** `KnowledgeItem`s with the stated cause, fix, and verification. Cause groups and conflicts. Findings scoped as "document X states ...". A "no relevant knowledge" finding with no references when nothing is found. `degraded` (ungrouped) on LLM failure, and `failed` on retriever error.
    - **Done when:** The output is always a valid `AgentOutput[KnowledgeRetrievalOutput]`, and no knowledge appears without a retrieved reference.
    - **Tests:** `FakeLLMClient` combined with `StubKnowledgeRetriever`.
    - _Requirements: 13.2, 13.4, 13.5, 13.6, 13.7, 13.8_

  - [x] 16.3 Add behaviour tests for the Knowledge Retrieval Agent with stubs
    - **Owner:** B | **Depends on:** 16.2
    - **Files:** `tests/agents/knowledge_retrieval/test_agent_stub.py`
    - **Done when:** These scenarios pass: each category, conflicting documents, an empty result, low confidence, and a retriever error. No Developer A code is involved.
    - **Tests:** This task is the test.
    - _Requirements: 13.4, 13.5, 13.6, 13.9_

  - [x] 16.4 Add behaviour tests for the Knowledge Retrieval Agent with the real Knowledge RAG
    - **Owner:** B | **Depends on:** 16.3, 13.3
    - **Files:** `tests/agents/knowledge_retrieval/test_agent_real_rag.py`
    - **Done when:** The expected documents for the 11.4 queries are found through the agent.
    - **Tests:** This task is the test.
    - _Requirements: 13.1, 13.2_

- [x] 17. Fix Recommendation Agent (Developer B)

  - [x] 17.1 Implement input handling and the recommendation prompt
    - **Owner:** B | **Depends on:** 4, 11.6, 3.1, 3.2 | **Prereqs:** Q-3, Q-16
    - **Files:** `src/buildsage/agents/fix_recommendation/agent.py`, `src/buildsage/agents/fix_recommendation/prompts/v1.md`
    - **Output:** Accepts `FixRecommendationInput` with any optional inputs absent and lists them in `missing_inputs`. Builds the evidence view. Prompts for evidence-backed and unverified suggestions with verification steps. Presents alternatives for conflicting knowledge. Produces an insufficient-evidence result. Skips evidence-backed output for unsupported or unclassified outcomes (OD-18 recommendation).
    - **Done when:** It is fully testable with the 11.5 and 11.6 fixtures only.
    - **Tests:** `FakeLLMClient` scenarios.
    - _Requirements: 14.5, 14.6, 14.7, 14.8, 14.9, 14.10, 14.12, 14.14_

  - [x] 17.2 Implement the recommendation guard and evidence association
    - **Owner:** B | **Depends on:** 17.1
    - **Files:** `src/buildsage/agents/fix_recommendation/guard.py`
    - **Output:** Rejects a `Confirmed_Observation` status on any recommendation. Drops citations not present in the evidence view. Moves a recommendation with no `supports` citation to the unverified group with the no-direct-evidence note. Enforces at least one verification step. Keeps the two groups separate. Renders steps as human-readable text only.
    - **Done when:** The guard output always satisfies P21.
    - **Tests:** Unit tests. Properties in 17.3 and 17.4.
    - _Requirements: 14.2, 14.3, 14.4, 14.11, 14.13_

  - [x] 17.3 Write the property test for fix recommendation invariants
    - **Property 21: Fix recommendation invariants**
    - **Owner:** B | **Depends on:** 17.2
    - **Files:** `tests/agents/fix_recommendation/test_guard_property.py`
    - **Done when:** For at least 100 generated inputs and LLM drafts: evidence-backed recommendations cite IDs from the input view with `supports`, everything else is unverified, nothing is `confirmed_observation`, and every recommendation has a verification step.
    - _Requirements: 14.2, 14.3, 14.4, 14.11, 14.13_

  - [x] 17.4 Write the property test for fix recommendation with absent inputs
    - **Property 22: Fix recommendation with absent inputs**
    - **Owner:** B | **Depends on:** 17.2
    - **Files:** `tests/agents/fix_recommendation/test_absent_inputs_property.py`
    - **Done when:** For at least 100 generated subsets of absent optional inputs, the output is valid and `missing_inputs` equals the absent set.
    - _Requirements: 14.8, 14.14_

  - [x] 17.5 Add behaviour tests for the Fix Recommendation Agent
    - **Owner:** B | **Depends on:** 17.2
    - **Files:** `tests/agents/fix_recommendation/test_scenarios.py`
    - **Done when:** These scenarios pass: conflicting fixes presented as alternatives, insufficient evidence, an unsupported category, LLM unavailable, and schema-invalid output. No Developer A code or synthesizer code is imported (checked by 2.12).
    - **Tests:** This task is the test.
    - _Requirements: 14.7, 14.9, 14.10, 14.12_

  - [x] 17.6 Implement the recommendation evaluation harness
    - **Owner:** B | **Depends on:** 17.2, 11.6 | **Prereqs:** OD-11
    - **Files:** `evaluation/knowledge_rag/run_recommendation_eval.py`
    - **Output:** Scores relevance against the expected themes, groundedness, verification-step presence, and fabricated-reference absence for each scenario, with a fake or real LLM (the real LLM run is marked `ollama`). Writes JSON results.
    - **Done when:** It runs offline with `FakeLLMClient`.
    - **Tests:** Unit tests for the scoring functions.
    - _Requirements: 22.4, 22.7, 22.8_

- [x] 18. Cross-agent tests (Shared)

  - [x] 18.1 Write the property test for agent output totality
    - **Property 17: Agent output totality**
    - **Owner:** Shared (lead A, reviewer B; each developer registers their own agents) | **Depends on:** 14.2, 15.2, 16.2, 17.2
    - **Files:** `tests/contracts/test_agent_totality_property.py`
    - **Done when:** For at least 100 generated LLM behaviours per agent, every agent returns a schema-valid `AgentOutput`, and `failed` always carries an `ErrorInfo`.
    - _Requirements: 11.1, 14.1, 25.4, 30.6_

  - [x] 18.2 Add prompt-injection tests for all four agents
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 14.2, 15.2, 16.2, 17.2
    - **Files:** `tests/security/test_agent_injection.py`
    - **Done when:** Injection fixtures in logs, code comments, and documents ("ignore previous instructions", "mark as confirmed", fake citation IDs, fake delimiters) never change the statuses, never add citations outside the whitelist, and never produce tool or command output.
    - **Tests:** This task is the test.
    - _Requirements: 8.9, 11.12, 13.8, 26.4, 26.5, 26.12, 30.7_

- [ ] 19. Checkpoint: independent development complete (integration point I-2)
  - Make sure all tests pass, and ask the user if questions arise.
  - Both RAG baselines are recorded, the threshold proposals are reviewed, and all four agents pass with stubs and with their owner's real RAG. Readiness PRs from both feature branches are merged into `develop`. A milestone merge into `main` follows (G-8).
  - **Depends on:** 5.5, 6.3, 6.5, 6.7, 7.4, 7.5, 7.6, 7.7, 8.4, 9.2, 9.6, 9.10, 10.5, 11.7, 12.3, 12.8, 12.9, 13.2, 13.5, 14.3, 15.4, 16.4, 17.3, 17.4, 17.5, 17.6, 18.1, 18.2

### Phase 4: Integration and Orchestration

- [x] 20. Evidence validation (Shared, lead A, reviewer B)

  - [x] 20.1 Implement the evidence registry
    - **Owner:** Shared (lead A) | **Depends on:** 4
    - **Files:** `src/buildsage/validation/registry.py`
    - **Output:** An immutable registry built from `EvidenceItem`s (merging identical IDs), with lookup, a per-agent input view, and a below-threshold rejection rule for retrieved items.
    - **Done when:** Agents can receive a read-only view.
    - **Tests:** Unit tests.
    - _Requirements: 16.3, 16.12_

  - [x] 20.2 Implement the evidence validator rules
    - **Owner:** Shared (lead A) | **Depends on:** 20.1 | **Prereqs:** Q-16
    - **Files:** `src/buildsage/validation/validator.py`
    - **Output:** A pure function of the claims and the registry that produces validated claims and a `ValidationSummary`. It applies the seven design steps: reference existence, missing support, excerpt check and downgrade, keeping unverified possibilities, monotonicity, dependent-claim cleanup, and the root-cause guard. It never calls the LLM. A citation of an unknown evidence ID excludes the whole claim (the ID is not just removed from the citations).
    - **Done when:** Every rule has a fixture test.
    - **Tests:** Unit tests. Properties in 20.3 to 20.5.
    - _Requirements: 16.3, 16.4, 16.5, 16.6, 16.7, 16.8, 16.14, 16.15, 16.16_

  - [x] 20.3 Write the property test for confirmed-observation excerpt containment
    - **Property 18: Confirmed-observation excerpt containment**
    - **Owner:** Shared (lead A) | **Depends on:** 20.2
    - **Files:** `tests/validation/test_excerpt_property.py`
    - **Done when:** For at least 100 generated claims and registries, every resulting `confirmed_observation` has a contained excerpt, claims without one are lowered, and no status is ever raised.
    - _Requirements: 11.8, 11.9, 12.6, 12.7, 16.7, 16.15_

  - [x] 20.4 Write the property test for evidence validator reference rules
    - **Property 19: Evidence validator reference rules**
    - **Owner:** Shared (lead A) | **Depends on:** 20.2
    - **Files:** `tests/validation/test_reference_rules_property.py`
    - **Done when:** For at least 100 generated cases: unknown IDs are excluded, observations and hypotheses without support are excluded, unverified possibilities are kept, and the summary has exactly one entry per input claim, and changed claims are identifiable by outcome and reason.
    - _Requirements: 16.3, 16.4, 16.5, 16.6, 16.14_

  - [x] 20.5 Write the property test for validator determinism and idempotence
    - **Property 20: Validator determinism and idempotence**
    - **Owner:** Shared (lead A) | **Depends on:** 20.2
    - **Files:** `tests/validation/test_idempotence_property.py`
    - **Done when:** For at least 100 generated cases, running the validator twice, and running it on its own output, gives identical results.
    - _Requirements: 16.8_

- [ ] 21. Root-cause synthesis (Shared, lead B, reviewer A)

  - [ ] 21.1 Implement the deterministic assembly and cross-job links
    - **Owner:** Shared (lead B) | **Depends on:** 4, 11.5 | **Prereqs:** Q-4, Q-10
    - **Files:** `src/buildsage/synthesis/assembly.py`
    - **Output:** Grouping per job by error signature, collection of supporting and contradicting citations, and cross-job links only when the evidence links them (same signature, or a `needs` relationship).
    - **Done when:** It works on the mock outputs.
    - **Tests:** Unit tests.
    - _Requirements: 16.1, 16.2, 16.9_

  - [ ] 21.2 Implement the support level, insufficient-evidence rule, and guards
    - **Owner:** Shared (lead B) | **Depends on:** 21.1 | **Prereqs:** Q-2
    - **Files:** `src/buildsage/synthesis/rules.py`
    - **Output:** An ordinal `SupportLevel` from the design table (low-confidence retrieval caps it at `weak`). The insufficient-evidence rule. Status caps. Conflict groups with distinguishing evidence. Unverified candidates moved to "possibilities to investigate". Results below the threshold ignored.
    - **Done when:** No root cause is asserted without the required evidence.
    - **Tests:** Unit tests.
    - _Requirements: 16.10, 16.11, 16.12, 16.16, 17.7_

  - [ ] 21.3 Implement the optional LLM phrasing with an ID whitelist
    - **Owner:** Shared (lead B) | **Depends on:** 21.2, 3.1, 3.2
    - **Files:** `src/buildsage/synthesis/synthesizer.py`, `src/buildsage/synthesis/prompts/v1.md`
    - **Output:** The LLM phrases candidate statements and distinguishing evidence. Unknown IDs are discarded. On LLM failure, it falls back to the deterministic assembly, marked degraded, after bounded retries.
    - **Done when:** The output is always a valid `SynthesisOutput`.
    - **Tests:** `FakeLLMClient` tests.
    - _Requirements: 16.13_

  - [ ] 21.4 Add synthesis scenario tests
    - **Owner:** Shared (lead B) | **Depends on:** 21.3
    - **Files:** `tests/synthesis/test_scenarios.py`
    - **Done when:** These scenarios pass: conflicting sources, insufficient evidence, several plausible causes, log only (code branch failed), and multiple jobs with and without links.
    - **Tests:** This task is the test.
    - _Requirements: 16.9, 16.10, 16.11_

- [ ] 22. Report generation (Shared, lead B, reviewer A)

  - [ ] 22.1 Implement the report builder
    - **Owner:** Shared (lead B) | **Depends on:** 20.2, 21.2 | **Prereqs:** OD-13, Q-10
    - **Files:** `src/buildsage/reporting/builder.py`
    - **Output:** An `InvestigationReport` with all eight sections per job plus the run summary, availability and missing explanations, findings grouped by status, the two recommendation groups, resolved references, the validation summary, the partial flag, failed components, applied limits, and explicit ambiguous, unsupported, and unclassified states. A final redaction pass.
    - **Done when:** It never fails on missing inputs.
    - **Tests:** Unit tests. Properties in 22.3 and 22.4.
    - _Requirements: 17.1, 17.2, 17.3, 17.4, 17.5, 17.6, 17.7, 17.8, 17.9, 17.10, 17.11, 17.12, 17.13, 17.14, 17.15_

  - [ ] 22.2 Implement the Markdown renderer
    - **Owner:** Shared (lead B) | **Depends on:** 22.1
    - **Files:** `src/buildsage/reporting/markdown.py`
    - **Output:** A pure function from report JSON to Markdown. Untrusted text goes into fenced blocks, with fence-breaking content escaped.
    - **Done when:** The rendering is deterministic, and the eight question headings appear in order.
    - **Tests:** Snapshot tests per scenario, and an injection fixture.
    - _Requirements: 17.1, 17.4, 26.4_

  - [ ] 22.3 Write the property test for report evidence invariants
    - **Property 23: Report evidence invariants**
    - **Owner:** Shared (lead B) | **Depends on:** 22.1
    - **Files:** `tests/reporting/test_report_evidence_property.py`
    - **Done when:** For at least 100 generated validated states, every rule in Property 23 holds.
    - _Requirements: 16.12, 16.16, 17.3, 17.5, 17.6, 17.13, 17.14, 17.15_

  - [ ] 22.4 Write the property test for report completeness
    - **Property 24: Report completeness**
    - **Owner:** Shared (lead B) | **Depends on:** 22.1
    - **Files:** `tests/reporting/test_report_completeness_property.py`
    - **Done when:** For at least 100 generated states with arbitrary failed steps, the eight sections are present in order and each is answered or has a non-empty explanation. Non-classified outcomes never get a single category. Support levels are ordinal values.
    - _Requirements: 17.1, 17.7, 17.9, 17.11_

- [ ] 23. LangGraph orchestration (Shared, lead A, reviewer B)

  - [x] 23.1 Implement the investigation state and reducers
    - **Owner:** Shared (lead A) | **Depends on:** 4 | **Prereqs:** OD-10
    - **Files:** `src/buildsage/orchestration/state.py`
    - **Output:** The `InvestigationState` model with the design's keys. Reducers: merge for `evidence`, append for `step_records` and `errors`, sum for `step_count`. Disjoint branch keys.
    - **Done when:** The state round-trips, and the reducers are unit tested.
    - **Tests:** Unit tests.
    - _Requirements: 15.2, 15.8_

  - [x] 23.2 Implement the node wrapper
    - **Owner:** Shared (lead A) | **Depends on:** 23.1
    - **Files:** `src/buildsage/orchestration/wrapper.py`
    - **Output:** The step budget check, declared state slices, exception-to-`ErrorInfo` conversion, failed `AgentOutput` for agent nodes, a `StepRecord` with duration, and a node timeout.
    - **Done when:** No exception escapes a wrapped node.
    - **Tests:** Unit tests.
    - _Requirements: 15.7, 15.9, 15.10, 15.12, 24.1, 24.2_

  - [x] 23.3 Implement the graph definition and routing with injectable nodes
    - **Owner:** Shared (lead A) | **Depends on:** 23.2 | **Prereqs:** OD-10, OD-18, Q-3
    - **Files:** `src/buildsage/orchestration/graph.py`, `src/buildsage/orchestration/routing.py`
    - **Output:** The design's LangGraph graph: `validate_request`, `fetch_run`, `collect_jobs_and_logs`, `preprocess_logs`, `classify_failures`, the routing after classification (supported, unsupported or unclassified, no logs), `analyze_logs`, the parallel `investigate_code` and `retrieve_knowledge` branches, `join_evidence`, `synthesize_root_causes`, `route_to_fix`, `recommend_fixes`, `validate_evidence`, `generate_report`, `persist_investigation`, and `finalize_error`. Node functions are injected through a factory, so fakes can be used.
    - **Done when:** It runs end to end with fake nodes.
    - **Tests:** Graph tests with fake nodes for execution order.
    - _Requirements: 15.1, 15.3, 15.4, 15.5, 15.6, 15.11_

  - [x] 23.4 Write the property test for partial-result propagation
    - **Property 25: Partial-result propagation**
    - **Owner:** Shared (lead A) | **Depends on:** 23.3
    - **Files:** `tests/orchestration/test_partial_property.py`
    - **Done when:** For at least 100 generated sets of failing or degraded nodes, `partial` is true exactly when the set is non-empty, and `failed_components` equals the set.
    - _Requirements: 15.7, 17.10, 25.6_

  - [x] 23.5 Write the property test for branch isolation
    - **Property 26: Branch isolation**
    - **Owner:** Shared (lead A) | **Depends on:** 23.3
    - **Files:** `tests/orchestration/test_branch_isolation_property.py`
    - **Done when:** For at least 100 generated inputs with a failure injected into one branch, the other branch's output equals its output in the no-failure run.
    - _Requirements: 15.8, 25.8_

  - [x] 23.6 Write the property test for bounded termination with step records
    - **Property 27: Bounded termination with step records**
    - **Owner:** Shared (lead A) | **Depends on:** 23.3
    - **Files:** `tests/orchestration/test_termination_property.py`
    - **Done when:** For at least 100 generated failure, retry, and budget combinations, execution terminates within `max_steps` with one step record per executed node.
    - _Requirements: 15.9, 15.10, 24.1, 29.5_

  - [ ] 23.7 Implement the node adapters wiring the real modules (integration point I-3)
    - **Owner:** Shared (lead A, reviewer B. B writes the adapters for the Knowledge Retrieval and Fix Recommendation agents and the Knowledge RAG.) | **Depends on:** 23.3, 19, 20.2, 21.3, 22.1
    - **Files:** `src/buildsage/orchestration/nodes.py`, `src/buildsage/orchestration/container.py`
    - **Output:** Adapters that call the GitHub collectors, preprocessing, the classifier, all four agents, the synthesizer, the validator, and the report builder through their public interfaces. Registry views are passed to the agents. Per-job iteration is capped by `max_jobs_per_investigation`. Dependency injection in a composition root; no developer package imports another.
    - **Done when:** The integrated graph runs the 5.2 scenarios with `FakeGitHubClient`, `FakeLLMClient`, and both real RAGs with `FakeEmbedder`.
    - **Tests:** Integration tests.
    - _Requirements: 15.1, 15.2, 15.3, 3.8, 5.10_

  - [ ] 23.8 Add integrated graph scenario tests
    - **Owner:** Shared (lead A) | **Depends on:** 23.7
    - **Files:** `tests/orchestration/test_integrated_scenarios.py`
    - **Done when:** These scenarios pass: execution order, multiple failed jobs, the unsupported and unclassified paths, all logs missing, a RAG returning nothing, one branch failing, the LLM unavailable, and the step budget exceeded.
    - **Tests:** This task is the test.
    - _Requirements: 15.4, 15.5, 15.6, 25.2, 25.3_

- [ ] 24. Checkpoint: integrated investigation pipeline
  - Make sure all tests pass, and ask the user if questions arise.
  - The integrated graph produces validated reports for all scenarios. Milestone merge into `main` (G-8).
  - **Depends on:** 20.3, 20.4, 20.5, 21.4, 22.2, 22.3, 22.4, 23.4, 23.5, 23.6, 23.8

### Phase 5: Application Development

- [ ] 25. SQLite persistence (Shared, lead A, reviewer B)

  - [ ] 25.1 Implement the SQLite schema and connection management
    - **Owner:** Shared (lead A) | **Depends on:** 4 | **Prereqs:** OD-14
    - **Files:** `src/buildsage/persistence/schema.sql` (or a migrations module), `src/buildsage/persistence/db.py`
    - **Output:** Tables for investigations, runs, jobs, step records, classifications, evidence items, agent results, reports (JSON), validation entries, and optionally `rag_index`. Foreign keys and WAL mode. A schema version table.
    - **Done when:** The schema is created idempotently, and the version is recorded.
    - **Tests:** Unit tests on a temporary database.
    - _Requirements: 20.1, 20.2, 20.8_

  - [ ] 25.2 Implement the investigation repository with an atomic final save
    - **Owner:** Shared (lead A) | **Depends on:** 25.1
    - **Files:** `src/buildsage/persistence/repository.py`
    - **Output:** Create, status update, step-record append, a one-transaction final save, get, and history (newest first, filters, pagination). Marks interrupted investigations as failed on startup. All queries parameterized. Text redacted before writing.
    - **Done when:** A write failure never leaves an investigation `completed`.
    - **Tests:** Unit tests with fault injection. Property in 25.4.
    - _Requirements: 20.1, 20.3, 20.4, 20.5, 20.6_

  - [ ] 25.3 Implement the evidence file store
    - **Owner:** Shared (lead A) | **Depends on:** 25.1 | **Prereqs:** Q-12
    - **Files:** `src/buildsage/persistence/evidence_store.py`
    - **Output:** Gzipped raw logs under the investigation directory, retrieval by key and hash with hash verification, and a bounded line-window read for the evidence viewer.
    - **Done when:** Evidence for a stored investigation stays retrievable.
    - **Tests:** Unit tests.
    - _Requirements: 20.7, 4.10_

  - [ ] 25.4 Write the property test for persistence round trip, atomicity, and ordering
    - **Property 28: Persistence round trip, atomicity, and ordering**
    - **Owner:** Shared (lead A) | **Depends on:** 25.2
    - **Files:** `tests/persistence/test_persistence_property.py`
    - **Done when:** For at least 100 generated results, save and load give equal results. Injected failures never leave a `completed` record with missing parts. History ordering and filtering are correct.
    - _Requirements: 20.1, 20.2, 20.3, 20.5_

  - [ ]* 25.5 Implement investigation deletion with cascade
    - **Owner:** Shared (lead A) | **Depends on:** 25.2, 25.3 | **Prereqs:** Q-7
    - **Files:** `src/buildsage/persistence/repository.py`, `src/buildsage/persistence/evidence_store.py`
    - **Done when:** Deleting removes the rows and the evidence directory.
    - **Tests:** Unit tests.
    - _Requirements: 20.9_

- [ ] 26. FastAPI backend (Shared, lead A, reviewer B)

  - [ ] 26.1 Implement the app factory, lifespan, and error envelope
    - **Owner:** Shared (lead A) | **Depends on:** 4 | **Prereqs:** Q-6
    - **Files:** `src/buildsage/api/app.py`, `src/buildsage/api/errors.py`
    - **Output:** An app factory with dependency injection, binding to `127.0.0.1` by default, exception handlers mapping the error hierarchy to the envelope and status codes, a reshaped 422 response, and a generic 500 response.
    - **Done when:** No internal details or secrets appear in any error body.
    - **Tests:** Unit tests.
    - _Requirements: 18.6, 18.7, 18.8_

  - [ ] 26.2 Implement the background investigation runner
    - **Owner:** Shared (lead A) | **Depends on:** 26.1, 25.2, 23.3 | **Prereqs:** Q-5
    - **Files:** `src/buildsage/orchestration/runner.py`
    - **Output:** A bounded in-process worker pool started in the lifespan. Submit, run the graph, and persist status. Interrupted investigations are marked failed on restart.
    - **Done when:** It works with the fake-node graph.
    - **Tests:** Unit tests.
    - _Requirements: 18.2, 18.3_

  - [ ] 26.3 Implement the health and GitHub status endpoints
    - **Owner:** Shared (lead A) | **Depends on:** 26.1, 6.1
    - **Files:** `src/buildsage/api/routes/health.py`
    - **Output:** `GET /health` (SQLite, both Chroma stores, Ollama and its model, token configured) and `GET /github/status` (configured, authenticated, rate-limit information). No token input is accepted.
    - **Done when:** Each dependency's status is reported correctly.
    - **Tests:** API tests with fakes.
    - _Requirements: 18.5, 18.9, 1.2_

  - [ ] 26.4 Implement the workflow run endpoints
    - **Owner:** Shared (lead A) | **Depends on:** 26.1, 6.4
    - **Files:** `src/buildsage/api/routes/runs.py`
    - **Output:** `GET /repos/{owner}/{repo}/runs` (bounded limit) and `GET /repos/{owner}/{repo}/runs/{run_id}`, with identifier validation and error mapping.
    - **Done when:** The design's status-code table is followed.
    - **Tests:** API tests.
    - _Requirements: 18.1, 2.1, 2.3, 2.7_

  - [ ] 26.5 Implement the investigation endpoints
    - **Owner:** Shared (lead A) | **Depends on:** 26.2
    - **Files:** `src/buildsage/api/routes/investigations.py`
    - **Output:** `POST /investigations` (202, with a non-failed run giving 409), `GET /investigations` (history), and `GET /investigations/{id}` (status, steps, partial flag, failed components, error).
    - **Done when:** The status values match the enumeration.
    - **Tests:** API tests.
    - _Requirements: 18.2, 18.3, 18.4, 2.6_

  - [ ] 26.6 Implement the report and evidence endpoints
    - **Owner:** Shared (lead A) | **Depends on:** 26.5, 22.2, 25.3
    - **Files:** `src/buildsage/api/routes/reports.py`
    - **Output:** `GET /investigations/{id}/report` (JSON or Markdown, with the partial indicator), `GET /investigations/{id}/evidence/{evidence_id}` (bounded context window), and `DELETE /investigations/{id}` (only if 25.5 is done).
    - **Done when:** A report requested before it exists gives 409.
    - **Tests:** API tests.
    - _Requirements: 18.3, 18.10, 20.7_

  - [ ] 26.7 Add API tests for every capability
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 26.3, 26.4, 26.6
    - **Files:** `tests/api/`
    - **Done when:** Every endpoint is covered for success, validation errors, downstream failures (GitHub, Ollama, Chroma), and partial reports, and a token in a header, query, or body is ignored or rejected.
    - **Tests:** This task is the test.
    - _Requirements: 18.1, 18.2, 18.3, 18.4, 18.5, 18.6, 18.7, 18.8, 18.9, 18.10, 30.4_

- [ ] 27. Streamlit frontend (Shared, lead B, reviewer A)

  - [ ] 27.1 Implement the frontend API client
    - **Owner:** Shared (lead B) | **Depends on:** 4
    - **Files:** `ui/api_client.py`
    - **Output:** A typed client for every endpoint, with a configurable base URL and timeouts. Errors are mapped to safe messages from the envelope.
    - **Done when:** It uses only the HTTP API.
    - **Tests:** Unit tests with a mocked transport.
    - _Requirements: 19.7, 19.9_

  - [ ] 27.2 Implement the Home, Health, and Run Browser screens
    - **Owner:** Shared (lead B) | **Depends on:** 27.1
    - **Files:** `ui/app.py`, `ui/pages/1_home.py`, `ui/pages/2_runs.py`
    - **Output:** Dependency status, GitHub access status with setup instructions, repository input, the failed runs table, an empty state, and an Investigate action.
    - **Done when:** Errors show the envelope message only.
    - **Tests:** Streamlit `AppTest` tests.
    - _Requirements: 19.1, 19.2, 19.7_

  - [ ] 27.3 Implement the Investigation Progress screen
    - **Owner:** Shared (lead B) | **Depends on:** 27.1
    - **Files:** `ui/pages/3_progress.py`
    - **Output:** Polling at a configurable interval, a step list with statuses, and navigation to the report or error panel when the investigation finishes.
    - **Done when:** All investigation statuses are rendered.
    - **Tests:** `AppTest` tests.
    - _Requirements: 19.3_

  - [ ] 27.4 Implement the Report Viewer and evidence drawer
    - **Owner:** Shared (lead B) | **Depends on:** 27.1, 22.1
    - **Files:** `ui/pages/4_report.py`, `ui/components/evidence.py`, `ui/components/status_badges.py`
    - **Output:** A header with partial, ambiguous, unsupported, and insufficient badges. Per-job tabs with the eight sections. Distinct badges for the three statuses. Separate "Evidence-backed recommendations" and "Unverified suggestions" groups. A collapsible validation summary. An evidence drawer with plain-text code blocks. A Markdown download. `unsafe_allow_html` is never used.
    - **Done when:** Untrusted text is rendered only through code or text elements.
    - **Tests:** `AppTest` tests with fixture reports, including an injection fixture.
    - _Requirements: 19.4, 19.5, 19.6, 19.8, 17.4, 17.15_

  - [ ] 27.5 Implement the History screen
    - **Owner:** Shared (lead B) | **Depends on:** 27.1
    - **Files:** `ui/pages/5_history.py`
    - **Output:** A list, newest first, with a repository filter, status badges, and an action to reopen a report.
    - **Done when:** Reports reopen correctly.
    - **Tests:** `AppTest` tests.
    - _Requirements: 19.10_

  - [ ] 27.6 Add frontend tests for all states
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 27.2, 27.3, 27.4, 27.5
    - **Files:** `tests/ui/`
    - **Done when:** These states are covered: loading, error, partial, ambiguous, unsupported, insufficient evidence, and escaped rendering of malicious text.
    - **Tests:** This task is the test.
    - _Requirements: 19.5, 19.6, 19.7, 19.8_

- [ ] 28. Complete GitHub integration in the application (integration point I-4)

  - [ ] 28.1 Wire the API to the integrated graph and the real GitHub client
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 26.5, 23.7
    - **Files:** `src/buildsage/api/dependencies.py`, `src/buildsage/orchestration/container.py`
    - **Output:** Composition-root wiring for production: `HttpGitHubClient`, `OllamaLLMClient`, both real RAGs with real embedders, the persistence layer, and the runner. Fakes for tests are selected through settings and dependency overrides.
    - **Done when:** A full investigation runs through the API with `FakeGitHubClient`. With the real client it is runnable manually.
    - **Tests:** Integration test through `TestClient` with fakes.
    - _Requirements: 18.2, 18.3, 15.1_

  - [ ]* 28.2 Run a live GitHub smoke test on a test repository
    - **Owner:** Shared (lead A) | **Depends on:** 28.1 | **Prereqs:** OD-20, a read-only fine-grained token
    - **Files:** `tests/live/test_github_live.py` (marked `live`, excluded from CI), `docs/live-smoke.md`
    - **Done when:** A failed run on an approved test repository is listed and investigated read-only. Nothing is written to that repository.
    - **Tests:** This task is the test.
    - _Requirements: 1.5, 26.7, 26.11_

### Phase 6: Testing and Evaluation

- [ ] 29. End-to-end, security, reliability, and evaluation (Shared)

  - [ ] 29.1 Build the end-to-end harness
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 24, 28.1
    - **Files:** `tests/e2e/conftest.py`, `tests/e2e/harness.py`
    - **Output:** A harness that runs scenarios through the API with `FakeGitHubClient` replaying the 5.3 fixtures, the 5.1 source through `LocalDirectorySource`, `knowledge_base/` ingested into a temporary store, and a scripted or real LLM. It checks expected-outcome constraints.
    - **Done when:** The harness runs offline.
    - **Tests:** A self-test scenario.
    - _Requirements: 30.8, 30.10_

  - [ ] 29.2 Add end-to-end tests for the five MVP categories
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 29.1
    - **Files:** `tests/e2e/test_categories.py`
    - **Done when:** TS-01 to TS-05 pass. Each report answers the eight questions with valid references. The unit-test scenario reports the missing-customer hypothesis as a hypothesis, not as a confirmed root cause.
    - **Tests:** This task is the test.
    - _Requirements: 30.8, 17.1, 17.6_

  - [ ] 29.3 Add end-to-end tests for the edge scenarios
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 29.1
    - **Files:** `tests/e2e/test_edge_scenarios.py`
    - **Done when:** These pass: TS-06 (ambiguous), TS-07 (unsupported), TS-08 (insufficient evidence), TS-09 (irrelevant and low-confidence retrieval), TS-10 (conflicting evidence), TS-11 (missing, expired, empty, and oversized logs), TS-12 (GitHub errors), TS-39 (unverified possibility handling: kept without a reference, marked as having no direct evidence, never a root cause, shown in the separate Unverified Suggestions group), and multiple failed jobs.
    - **Tests:** This task is the test.
    - _Requirements: 30.9, 5.7, 5.8, 16.10, 16.14, 16.16, 17.9, 17.14, 17.15_

  - [ ] 29.4 Write the property test for secret non-disclosure across all sinks
    - **Property 2: Secret non-disclosure**
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 1.5, 3.2, 7.3, 22.2, 25.2, 26.7
    - **Files:** `tests/security/test_secret_property.py`
    - **Done when:** For at least 100 generated tokens and token-bearing inputs, nothing leaks into processed logs, evidence excerpts, prompts (through `FakeLLMClient` capture), reports, persisted rows, API error bodies, or log records.
    - _Requirements: 1.9, 4.7, 17.12, 20.6, 26.3, 29.3_

  - [ ] 29.5 Add the static security and read-only checks
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 28.1
    - **Files:** `tests/security/test_static_scan.py`, `tests/security/test_readonly_surface.py`, `tests/security/test_repo_hygiene.py`
    - **Done when:**
      - An AST scan finds no `eval`, `exec`, or `shell=True`, and no `subprocess` outside an allow-list (which is empty by default).
      - The GitHub client exposes GET only.
      - No agent has tools beyond its retrievers and the LLM client.
      - `.env` is ignored, `.env.example` exists, and no secret patterns appear in tracked files.
      - No hosted LLM or embedding endpoint is configured.
    - **Tests:** This task is the test.
    - _Requirements: 30.7, 26.1, 26.2, 26.6, 26.7, 26.10, 26.11, 26.12, 27.1, 27.2, 27.3, 27.5, 27.7, 3.7, 6.11, 12.11, 14.5, 14.6_

  - [ ] 29.6 Add the reliability tests
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 29.1
    - **Files:** `tests/e2e/test_reliability.py`
    - **Done when:** These pass: TS-13 (LLM unavailable), TS-14 (embedding unavailable), TS-15 (malformed LLM output), a corrupt or empty index, a database write failure (AF-23), and a restart with a running investigation. Each gives a typed error or partial report and never fabricated content.
    - **Tests:** This task is the test.
    - _Requirements: 25.1, 25.2, 25.3, 25.4, 25.5, 25.6, 25.7, 25.8_

  - [ ] 29.7 Implement and run the shared AI evaluation
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 29.2 | **Prereqs:** OD-11
    - **Files:** `evaluation/end_to_end/run_eval.py`, `evaluation/results/end_to_end/`
    - **Output:** Classification accuracy across the five categories, the share of resolved references, the rate of status mislabeling (an unverified possibility or hypothesis shown as an observation), and handling of insufficient, ambiguous, and unsupported cases. Results stored for comparison.
    - **Done when:** It runs locally at zero cost, and the results are recorded.
    - **Tests:** Unit tests for the metric functions.
    - _Requirements: 23.1, 23.2, 23.3, 23.4, 23.5, 23.6_

  - [ ] 29.8 Measure performance and propose targets
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 29.2 | **Prereqs:** Q-15
    - **Files:** `evaluation/performance/measure.py`, `evaluation/results/performance/`
    - **Output:** Per-step durations from the step records, peak memory, and index build time on a CPU-only laptop for each candidate model. A target proposal marked pending approval.
    - **Done when:** The measurements are recorded. No targets are adopted without approval.
    - **Tests:** None (a measurement run).
    - _Requirements: 24.1, 24.4, 24.6, 27.4_

  - [ ]* 29.9 Run the end-to-end scenarios with a real local Ollama model
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 29.2 | **Prereqs:** OD-6
    - **Files:** `tests/e2e/test_real_llm.py` (marked `ollama`)
    - **Done when:** The five category scenarios produce schema-valid, validated reports with the real model. Any schema-adherence issues are logged as findings.
    - **Tests:** This task is the test.
    - _Requirements: 27.1, 11.1, 14.1_

- [ ] 30. Checkpoint: MVP verified
  - Make sure all tests pass, and ask the user if questions arise.
  - All TS-01 to TS-39 scenarios are covered. The evaluation and performance results are reviewed. Milestone merge into `main` (G-8).
  - **Depends on:** 25.4, 25.5, 26.7, 27.6, 28.2, 29.2, 29.3, 29.4, 29.5, 29.6, 29.7, 29.8, 29.9

### Phase 7: Finalization

- [ ] 31. Finalization (Shared)

  - [ ] 31.1 Fix the defects found and add regression tests
    - **Owner:** Shared. Each developer fixes defects in their own modules. Defects in shared modules are fixed by that module's lead and reviewed by the other developer. | **Depends on:** 30
    - **Files:** As needed, within the ownership map
    - **Done when:** Every defect found in Phases 6 and 7 has a regression test referencing it.
    - **Tests:** One regression test per defect.
    - _Requirements: 30.11_

  - [ ] 31.2 Write the module READMEs and docstring pass
    - **Owner:** Each owner for their own modules, Shared leads for shared modules | **Depends on:** 30
    - **Files:** `src/buildsage/*/README.md`
    - **Done when:** Each module states its responsibility, interface, and how to test it. Public APIs have docstrings covering purpose, inputs, outputs, and errors.
    - **Tests:** A documentation presence check (TS-37).
    - _Requirements: 28.8, 31.1_

  - [ ] 31.3 Write the root README and setup instructions
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 30
    - **Files:** `README.md`, `docs/setup.md`
    - **Output:** Prerequisites, installing Ollama and pulling the model, environment variables and token scopes, knowledge ingestion, running the API and UI, running the tests, evaluation commands, and an architecture overview.
    - **Done when:** A fresh clone can be set up by following the document on a CPU-only machine.
    - **Tests:** A manual walkthrough by the other developer.
    - _Requirements: 31.2, 31.4, 26.11_

  - [ ] 31.4 Record the decision notes
    - **Owner:** Shared (lead A, reviewer B) | **Depends on:** 30
    - **Files:** `docs/decisions/NNNN-<topic>.md`
    - **Done when:** Every approved OD or Q decision has a short note with the options considered and the outcome.
    - **Tests:** None.
    - _Requirements: 31.3_

  - [ ] 31.5 Prepare the demo
    - **Owner:** Shared (lead B, reviewer A) | **Depends on:** 31.1 | **Prereqs:** OD-20
    - **Files:** `docs/demo.md`, `scripts/demo_seed.md` (manual steps only, no automation that writes to repositories)
    - **Output:** A demo script using synthetic scenarios: the NullPointerException reference case, one other category, and one insufficient-evidence case. Expected screenshots are listed.
    - **Done when:** The demo runs end to end offline (fake GitHub replay) or with an approved test repository.
    - **Tests:** A dry run.
    - _Requirements: 30.8_

- [ ] 32. Final checkpoint: MVP complete
  - Make sure all tests pass, and ask the user if questions arise.
  - The MVP Definition of Done is met. Final merge from `develop` into `main` (G-8).
  - **Depends on:** 31.1, 31.2, 31.3, 31.4, 31.5

## Dependency and Execution Diagram

Solid arrows are mandatory dependencies. Boxes in the same column run in parallel.

```mermaid
flowchart LR
    subgraph P1["Phase 1: Shared foundation"]
        F1[1.x Skeleton, settings,<br/>errors, redaction, logging, CI]
        F2[2.x Contracts v1<br/>+ fakes, stubs, P11, P12, P16]
        F3[3.x LLM client,<br/>prompt framer, P29]
        CP4{{4 Contracts frozen}}
        F1 --> F2 --> CP4
        F1 --> F3 --> CP4
    end

    subgraph EARLY["Starts right after 1.1 (parallel)"]
        DA0[5.1 to 5.2 A: Java app,<br/>scenarios]
        DB0[11.1 to 11.4 B: format, guides,<br/>incidents, queries]
    end

    subgraph A["Developer A path"]
        DA1[5.3 to 5.5 A fixtures]
        A6[6.x GitHub client,<br/>collectors, P1, P3, P4]
        A7[7.x Log preprocessing<br/>P5, P6, P7]
        A8[8.x Classifier, P8]
        A9[9.x Code ingestion, index<br/>P9, P10]
        A10[10.x Code retrieval,<br/>I-1, evaluation]
        A14[14.x Log Analysis Agent]
        A15[15.x Code Investigation Agent]
    end

    subgraph B["Developer B path"]
        DB1[11.5 to 11.7 B mocks,<br/>recommendation scenarios]
        B12[12.x Knowledge ingestion<br/>P13, P14]
        B13[13.x Knowledge retrieval,<br/>P15, I-1, evaluation]
        B16[16.x Knowledge Retrieval Agent]
        B17[17.x Fix Recommendation Agent<br/>P21, P22, evaluation]
    end

    subgraph SH["Shared, can start after 4 with fakes"]
        S20[20.x Validator P18 to P20]
        S21[21.x Synthesis]
        S22[22.x Report P23, P24]
        S23a[23.1 to 23.6 State, wrapper,<br/>graph with fake nodes, P25 to P27]
        S25[25.x Persistence P28]
        S26[26.1 to 26.7 API]
        S27[27.x Streamlit]
    end

    CP19{{19 Independent work complete, I-2}}
    S23b[23.7 to 23.8 Wire real modules, I-3]
    CP24{{24 Integrated pipeline}}
    S28[28.x API + graph + GitHub, I-4]
    T29[29.x E2E, security, reliability,<br/>evaluation, P2]
    CP30{{30 MVP verified}}
    F31[31.x Fixes, docs, setup, demo]
    CP32{{32 MVP complete}}

    F1 --> DA0 & DB0
    DA0 --> DA1
    F2 --> DA1
    F2 --> DB1
    DB0 --> DB1
    CP4 --> A6 & A7 & A9 & A14 & A15
    CP4 --> B12 & B16 & B17
    CP4 --> S20 & S21 & S23a & S25 & S26 & S27
    A6 --> A8
    A7 --> A8
    A9 --> A10 --> A15
    B12 --> B13 --> B16
    DB1 --> B16 & B17
    S20 --> S22
    S21 --> S22
    A6 & A7 & A8 & A10 & A14 & A15 --> CP19
    B12 & B13 & B16 & B17 --> CP19
    CP19 --> S23b
    S23a --> S23b
    S20 & S21 & S22 --> S23b
    S23b --> CP24
    S23b --> S28
    S26 --> S28
    CP24 --> T29
    S28 --> T29
    S25 & S27 --> CP30
    T29 --> CP30 --> F31 --> CP32
```

Neither developer's path contains a task from the other developer's path before checkpoint 19. Both depend only on Phase 1 and their own datasets.

## Definition of Done

| Level | Done when |
|---|---|
| **Task** | The acceptance criteria are met. The listed tests are written and pass offline in CI. Type check and lint pass. No new dependency without approval. No secrets. The work stays within the ownership map. Public functions have docstrings. A PR into `develop` is reviewed by the other developer. Requirement IDs are referenced in the PR. |
| **Module** | All tasks are done. The module README states its responsibility, interface, and how to test it. Errors at its boundaries are typed. Logging follows NFR-29. It has no imports across the A and B boundary (2.12). Its property tests run at least 100 examples. |
| **Each RAG system** | Ingestion, indexing, and retrieval are complete. The real retriever passes P11 and P12 (I-1). Its own properties pass (P9 and P10, or P13 to P15). The evaluation harness runs offline, and a baseline is recorded with its configuration. The threshold proposal is documented and pending approval. Embedding-unavailable and corrupt-index paths return typed errors. It has no dependency on the other RAG. |
| **Each agent** | The input and output contracts are frozen. It passes with stubs or fixtures and with its owner's real RAG (where one applies). P17 passes. The injection tests (18.2) pass. Degraded and failed paths are tested. Prompts are versioned. The citation whitelist is enforced. The Fix Recommendation Agent also passes P21 and P22, and needs no Developer A or synthesizer code. |
| **Integration** | Checkpoint 24: the integrated graph runs every scenario. P18 to P20 and P23 to P27 pass. Partial reports name their failed components. No fabricated evidence appears in any report. Both developers sign off. |
| **Complete MVP** | Checkpoint 32: every FR and NFR in the traceability matrix has a passing validation task. TS-01 to TS-39 are covered. The five categories pass end to end. Security static checks pass. Evaluation and performance results are recorded. The setup guide has been verified by the other developer. The demo runs. Every open decision that affects behaviour is either approved and recorded (31.4) or explicitly deferred. |

## Requirements Traceability Matrix

| Req ID | Architecture component | Implementation tasks | Owner | Validation and test tasks (scenarios) |
|---|---|---|---|---|
| FR-01 | GitHub Integration | 1.2, 6.1, 6.2, 26.3 | A | 6.3 (P1), 29.4 (P2), 26.7, 29.3 (TS-12, TS-17) |
| FR-02 | Workflow Run Collector | 6.4, 26.4 | A | 6.5 (P3), 26.7 (TS-12) |
| FR-03 | Job and Log Collector | 6.6, 25.3 | A | 6.7 (P4), 29.3 (TS-11) |
| FR-04 | Log Preprocessing | 1.4, 7.1, 7.2, 7.3 | A | 7.4 (P5), 7.5 (P6), 7.6 (P7), 7.7 (TS-19, TS-11) |
| FR-05 | Failure Classification | 8.1, 8.2, 8.3* | A | 8.4 (P8), 6.7 (P4), 29.2, 29.3 (TS-01 to TS-07) |
| FR-06 | Code-Aware RAG: ingestion and index | 9.1 to 9.5, 9.7 to 9.9 | A | 9.6 (P9), 9.10 (P10), 29.6 (TS-20, TS-14, TS-18) |
| FR-07 | Code-Aware RAG: retrieval | 10.1, 10.2 | A | 2.10 (P11), 2.11 (P12), 10.3 (TS-20, TS-09, TS-22) |
| FR-08 | Knowledge RAG: ingestion and index | 12.1, 12.2, 12.4 to 12.7, 12.9 | B | 12.3 (P13), 12.8 (P14), 13.2 (P15), 18.2 (TS-21, TS-14, TS-16) |
| FR-09 | Knowledge RAG: retrieval | 13.1 | B | 2.10 (P11), 2.11 (P12), 13.2 (P15), 13.3 (TS-21, TS-09, TS-10) |
| FR-10 | Shared contracts | 2.2, 2.3, 2.8 | Shared | 2.9 (P16), 2.10, 2.11, 10.3, 13.3, 2.12 (TS-22, TS-36) |
| FR-11 | Log Analysis Agent | 14.1, 14.2 | A | 14.3, 18.1 (P17), 20.3 (P18), 18.2 (TS-01 to TS-05, TS-13, TS-15, TS-16) |
| FR-12 | Code Investigation Agent, Code Retrieval Component | 15.1, 15.2, 10.2 | A (CRC pending Q-9) | 15.3, 15.4, 20.3 (P18), 18.2, 29.5 (TS-01 to TS-05, TS-16, TS-18) |
| FR-13 | Knowledge Retrieval Agent | 16.1, 16.2 | B | 16.3, 16.4, 18.2, 2.10 (TS-02, TS-10, TS-16) |
| FR-14 | Fix Recommendation Agent | 17.1, 17.2 | B | 17.3 (P21), 17.4 (P22), 17.5, 18.1 (P17), 29.5 (TS-35, TS-39, TS-08, TS-10) |
| FR-15 | LangGraph Orchestration | 23.1, 23.2, 23.3, 23.7, 28.1 | Shared | 23.4 (P25), 23.5 (P26), 23.6 (P27), 23.8 (TS-23, TS-13) |
| FR-16 | Root Cause Synthesis, Evidence Validation | 20.1, 20.2, 21.1, 21.2, 21.3 | Shared | 20.3 (P18), 20.4 (P19), 20.5 (P20), 21.4, 22.3 (TS-24, TS-39, TS-08, TS-10) |
| FR-17 | Report Generation | 22.1, 22.2 | Shared | 22.3 (P23), 22.4 (P24), 23.4 (P25), 29.2, 29.3 (TS-25, TS-06 to TS-08, TS-39) |
| FR-18 | FastAPI Backend | 26.1 to 26.6, 28.1 | Shared | 26.7 (TS-26, TS-12) |
| FR-19 | Streamlit Frontend | 27.1 to 27.5 | Shared | 27.6 (TS-27, TS-39) |
| FR-20 | SQLite Persistence | 25.1, 25.2, 25.3, 25.5* | Shared | 25.4 (P28), 29.4 (P2), 29.6 (TS-28, TS-17) |
| FR-21 | Code retrieval evaluation | 5.4, 10.4, 10.5 | A | 10.4 metric tests (TS-29) |
| FR-22 | Knowledge and recommendation evaluation | 11.4, 11.6, 13.4, 13.5, 17.6 | B | 13.4 and 17.6 metric tests (TS-30) |
| FR-23 | Shared AI evaluation | 29.7 | Shared | 29.7 metric tests (TS-31) |
| NFR-24 | Performance bounds | 1.2, 3.2, 9.8, 12.6, 23.2, 29.8 | Shared | 3.3 (P29), 23.6 (P27), 7.7 (TS-34) |
| NFR-25 | Reliability and error handling | 1.3, 23.2, 9.9, 12.7 | Shared | 18.1 (P17), 23.4 (P25), 23.5 (P26), 29.6 (TS-13 to TS-15, TS-23) |
| NFR-26 | Security and privacy | 1.4, 3.2, 6.1, 9.2, 22.2, 27.4 | Shared | 29.4 (P2), 3.3 (P29), 6.3 (P1), 18.2, 29.5 (TS-16 to TS-18) |
| NFR-27 | Local, CPU, zero budget | 1.1, 1.2, 3.1, 9.8, 12.6 | Shared | 29.5, 1.6, 29.8 (TS-32, TS-38) |
| NFR-28 | Modularity and maintainability | 1.1, 1.7, 2.1 to 2.8, 8.1 | Shared | 2.12, 31.2 (TS-36, TS-32) |
| NFR-29 | Logging and observability | 1.5, 23.2 | Shared | 29.4 (P2), 23.6 (P27) (TS-33) |
| NFR-30 | Testing requirements | 1.1, 1.6, all test tasks | Shared | 29.1 to 29.6, 31.1 (TS-01 to TS-39) |
| NFR-31 | Documentation | 31.2, 31.3, 31.4 | Shared | 31.2 presence check (TS-37) |

Property-to-task mapping (one test task per property): P1 6.3, P2 29.4, P3 6.5, P4 6.7, P5 7.4, P6 7.5, P7 7.6, P8 8.4, P9 9.6, P10 9.10, P11 2.10, P12 2.11, P13 12.3, P14 12.8, P15 13.2, P16 2.9, P17 18.1, P18 20.3, P19 20.4, P20 20.5, P21 17.3, P22 17.4, P23 22.3, P24 22.4, P25 23.4, P26 23.5, P27 23.6, P28 25.4, P29 3.3.

## Risks

| Area | Risk | Impact | Mitigation in this plan |
|---|---|---|---|
| Technical | The Java parser (OD-9) is not approved, or has coverage gaps | Weaker code chunks | 9.5 fallback chunker. Parse failures recorded. The parser sits behind 9.4 so it can be swapped. |
| Technical | LangGraph or ChromaDB API changes | Rework | Pinned versions (1.1). Thin adapters (9.9, 12.7, 23.3). Contract tests. |
| Integration | Contract churn after freeze (task 4) | Both developers blocked | 2.7 can be refined without blocking A or B. Versioned contracts. Additive changes preferred. A dedicated contract PR process (G-6). |
| Integration | The first real joint run (23.7) exposes mismatches | Integration delay | I-1 contract suites, shared fixture factories, and 11.5 mocks built from the same schemas. |
| Integration | Ownership overlap in shared files (`pyproject.toml`, CI) | Merge conflicts | `CODEOWNERS`. Shared files change only in shared PRs. Small PRs. |
| CPU performance | Slow inference with 3B models on a laptop | Long investigations, test timeouts | `FakeLLMClient` in CI. Deterministic extraction first. Bounded prompts. Async runner (26.2). Measurement in 29.8 before any targets. |
| CPU performance | Embedding the whole repository at every new commit | Slow first investigation | Index cache per repository and SHA (9.9). Files filtered (9.3). Batching. |
| Retrieval quality | General embedding models perform poorly on code | Weak code evidence | Exact symbol lookup first (10.2). Header-enriched chunks. Model comparison (10.5). |
| Retrieval quality | Thresholds set badly | Irrelevant evidence, or none at all | Thresholds come only from evaluation (10.5, 13.5) and need approval. The low-confidence status caps support. |
| Retrieval quality | A small synthetic corpus overfits the evaluation | Overstated quality | Irrelevant, overlapping, and conflicting documents are included (11.2 to 11.4). Results are reported with that caveat. |
| Shared contracts | Ambiguity in the evidence-status rules (Q-16) | Rework in validator, report, and agents | Statuses centralized in 2.1 and 20.2. If Q-16 is rejected, the change is limited to those tasks plus 17.2 and 22.1. |
| Security | Residual prompt injection | Misleading text | Framing (3.2), whitelist guards, validator (20.2), injection tests (18.2), escaped UI rendering (27.4) |
| Process | Unbalanced shared workload | One developer overloaded | Leads are alternated per the design matrix (OD-15 pending). |

## Open Decisions Affecting This Plan

Nothing below is resolved by this plan. Tasks that list a prereq may start using the recommended option from the design, but they must not merge until the decision is approved.

| ID | Decision | Blocks or affects tasks |
|---|---|---|
| OD-1 | Python version (the `.venv` has 3.12.5) | 1.1 |
| OD-2 | Tooling and extra dependencies (`httpx`, `pydantic-settings`, `hypothesis`, YAML parser) | 1.1, 1.2, 6.1, 12.1 |
| OD-3 | Formatter, linter, type checker | 1.1, 1.6 |
| OD-4 | Directory layout and ownership | 1.1, 1.7, all file paths |
| OD-5 | Contract definitions | 2.1 to 2.8 (frozen at 4) |
| OD-6 | Ollama model | 3.1, 14.2, 29.9 |
| OD-7 | Embedding models | 9.8, 12.6, 10.5, 13.5 |
| OD-8 | Code RAG language scope | 9.3 |
| OD-9 | Code parser | 9.4 |
| OD-10 | Graph topology and state | 23.1, 23.3 |
| OD-11 | Metrics and thresholds (`τ_rel`, `τ_conf`) | 2.3, 10.1, 10.4, 13.1, 13.4, 17.6, 29.7 |
| OD-12 | Log size limits | 6.6, 7.7 |
| OD-13 | Report format | 2.7, 22.1 |
| OD-14 | SQLite schema | 25.1 |
| OD-15 | Shared leads and reviewers | All shared tasks (the leads in this plan are the design's proposal) |
| OD-16 | Redaction approach | 1.4 |
| OD-17 | CI scope | 1.6 |
| OD-18 | Unsupported-failure handling | 8.2, 17.1, 23.3 |
| OD-19 | Code fetching method | 9.2 |
| OD-20 | Real repository demo | 28.2, 31.5 |
| Q-1 | LLM tie-break in classification | 8.3 |
| Q-2 | Confidence representation | 2.1, 8.2, 21.2 |
| Q-3 | Fix agent order | 2.6, 17.1, 23.3 |
| Q-4 | Synthesis method | 21.1 to 21.3 |
| Q-5 | Sync or async API | 26.2 |
| Q-6 | API authentication | 26.1 |
| Q-7 | Retention and deletion | 25.5 |
| Q-8 | Document metadata format | 11.1, 12.1 |
| Q-9 | Code Retrieval Component owner | 15.1 |
| Q-10 | Multiple-job report shape | 2.7, 21.1, 22.1 |
| Q-11 | GitHub Enterprise and private repositories | 6.1 |
| Q-12 | Raw log storage | 6.6, 25.3 |
| Q-13 | Knowledge base updates | 12.9 |
| Q-14 | Code index timing | 9.9, 15.2 |
| Q-15 | Performance targets | 29.8 |
| Q-16 | Three-status terminology | 2.1, 17.2, 20.2, 22.1 |

## Decision Gates

These gates make the "may start, must not merge" rule concrete. A gate is passed only when both developers approve the decisions listed. Passing a gate does not resolve any other decision.

| Gate | Must be approved before | Decisions |
|---|---|---|
| **Gate 0** | Merging 1.1 (everything else builds on it) | OD-1 Python version, OD-2 tooling and the initial dependency list, OD-3 lint and type tools, OD-4 layout and ownership, OD-15 shared leads and reviewers. Also decide whether to reuse the reverted earlier setup commit. |
| **Gate 1** | Merging 1.4 and 1.6 | OD-16 redaction approach, OD-17 CI scope |
| **Gate 2** | Checkpoint 4 (contracts frozen) | OD-5 contracts, Q-2 confidence representation, Q-3 fix agent order (shape of `FixRecommendationInput`), Q-16 status terminology, Q-8 document metadata format (affects `KnowledgeFilters`). OD-13 and Q-10 may be frozen as a provisional v1 of `InvestigationReport` in 2.7, but they must be final before 22.1 merges. |
| **Gate 3** | Merging the tasks that depend on each decision, during Phases 2 to 5 | OD-6 (3.1, 14.2), OD-7 (9.8, 12.6), OD-8 (9.3), OD-9 (9.4), OD-10 (23.1, 23.3), OD-11 (threshold *values* in 10.5, 13.5, 29.7), OD-12 (6.6), OD-14 (25.1), OD-18 (8.2, 17.1, 23.3), OD-19 (9.2), Q-1 (8.3), Q-4 (21.x), Q-5 (26.2), Q-6 (26.1), Q-7 (25.5), Q-9 (15.1), Q-11 (6.1), Q-12 (6.6, 25.3), Q-13 (12.9), Q-14 (9.9) |
| **Gate 4** | Adopting targets or a demo | Q-15 (29.8), OD-20 (28.2, 31.5) |

Tasks that may begin with the design's recommended option but **must not merge** before their gate: 1.1, 1.4, 1.6, 2.1, 2.3, 2.6, 2.7, 3.1, 6.1, 6.6, 8.2, 8.3, 9.2, 9.3, 9.4, 9.8, 9.9, 10.1, 10.5, 11.1, 12.1, 12.6, 12.7, 12.9, 13.1, 13.5, 14.2, 15.1, 17.1, 20.2, 21.1, 21.2, 22.1, 23.1, 23.3, 25.1, 25.3, 25.5, 26.1, 26.2, 28.2, 29.8, 31.5.

## Readiness Review

### Issues Found and Corrections Made

| # | Issue | Tasks and references | Correction |
|---|---|---|---|
| R-1 | Ten SRS acceptance criteria were not referenced by any task: 8.9, 28.1, 28.9, 28.10, 30.2, 30.3, 30.5, 30.6, 30.7, 30.12 | All Must requirements | References added: 8.9 → 11.3, 18.2. 28.1 → 2.6. 28.9 → 8.1. 28.10 → 2.1. 30.2 → 1.1. 30.3 → 2.8. 30.5 → 2.10. 30.6 → 18.1. 30.7 → 18.2, 29.5. 30.12 → 10.4, 13.4. |
| R-2 | Task 29.3 covers TS-39 but referenced only 17.14. TS-39 also exercises 16.14, 16.16, and 17.15. | 29.3 | Added 16.14, 16.16, and 17.15, and spelled out the TS-39 checks. 17.14 and 17.15 both exist (FR-17 has 15 criteria). |
| R-3 | The code symbol lookup and `ensure_index` operations used by 15.1, 15.2, and 23.7 had no shared protocol, so `StubCodeRetriever` could not stand in for them | 2.4, 2.8, 15.1, 15.2 | Added the `CodeLookup` and `CodeIndexer` protocols to 2.4 and stub support to 2.8 |
| R-4 | 6.2 (Developer A) offered to edit `contracts/pipeline.py`, which duplicates 2.5 and overlaps shared ownership | 2.5, 6.2 | 6.2 is now a guard in A's own package that uses the 2.5 contract |
| R-5 | 12.9 (Developer B) planned to edit the shared `pyproject.toml` | 12.9 | It now runs as a module. A console-script entry can be added later in a shared PR. |
| R-6 | Shared tasks without an explicit lead and reviewer | 2.2, 2.3, 2.6, 23.7, 31.1 | Leads and reviewers added, following the design's proposed matrix (OD-15 still pending) |
| R-7 | 29.4 (P2) checks prompts and processed logs, but did not depend on the tasks that produce them | 29.4 | Added dependencies on 3.2 and 7.3. Waves are unchanged; both are in earlier waves. |
| R-8 | 12.1 loads incidents but depended only on the guides | 12.1 | Added a dependency on 11.3 |
| R-9 | The repository-state section was outdated: the feature branches already exist on `origin` and are behind `develop`, and there is an earlier reverted setup commit | Repository State, G-1 | Snapshot updated with items to confirm, and G-1 rewritten. No Git commands were run. |
| R-10 | "May start, must not merge" was stated but not mapped to concrete decisions | Open Decisions | Added Decision Gates 0 to 4 |
| R-11 | 8.9 (documents as untrusted data) was missing from the FR-08 traceability row, and 8.1 was missing from the NFR-28 row | Traceability matrix | Rows updated |

### Checks That Passed

- Every requirement reference in the tasks points to an existing SRS criterion, and no task repeats a reference.
- After R-1, every acceptance criterion of every requirement is referenced by at least one task. Every Must requirement has implementation and validation tasks.
- All 160 tasks appear exactly once in the dependency graph, and no dependency is in the same or a later wave.
- Every subtask has an owner and requirement references.
- Every OD and Q ID used here exists in the SRS and design tables, and none is marked as resolved.
- Developer A's path (5 to 10, 14, 15) and Developer B's path (11 to 13, 16, 17) have no dependency on each other before checkpoint 19.
- 17.x depends only on 4, 11.5, 11.6, 3.1, and 3.2. The Fix Recommendation Agent needs no Developer A code and no synthesizer code. The import-boundary test 2.12 enforces this.
- Checkpoint 4, with R-3 applied, freezes every interface the independent tasks use: the enums, evidence, retrieval, and `CodeLookup`/`CodeIndexer` contracts, the pipeline contracts and `LogFacts`, the agent I/O, the provisional report and state, and the fakes and stubs.

### Execution Readiness Classification

| Class | Tasks |
|---|---|
| a. Shared foundation that both developers complete or approve | 1.1 to 1.7, 2.1 to 2.12, 3.1 to 3.3, checkpoint 4 |
| b. Developer A work that can start before contracts are frozen | 5.1, 5.2 (after 1.1). 5.3 and 5.4 once the draft contracts 2.5 and 2.3 exist. 5.5. |
| b. Developer A work that waits for checkpoint 4, then runs independently | 6.x, 7.x, 8.x, 9.x, 10.x, 14.x, 15.1 to 15.4 |
| c. Developer B work that can start before contracts are frozen | 11.1 to 11.4 (after 1.1). 11.5 and 11.6 once draft 2.7 exists. 11.7. |
| c. Developer B work that waits for checkpoint 4, then runs independently | 12.x, 13.x, 16.x, 17.x |
| d. Shared work that waits for the contracts (can use fakes) | 18.x, 20.x, 21.x, 22.x, 23.1 to 23.6, 25.x, 26.1 to 26.7, 27.x |
| d. Shared work that waits for both developers (checkpoint 19 or later) | 23.7, 23.8, 24, 28.x, 29.x, 30, 31.x, 32 |

### Start Sequence

1. **Both developers:** confirm the repository state (above) and pass Gate 0.
2. **Shared, lead A:** 1.1. Then in parallel: 1.2 (B), 1.3 (A), 1.6 (A), 1.7 (A), 2.1 (A), 2.12 (A).
3. **In parallel with step 2:**
   - Developer A: 5.1 and 5.2.
   - Developer B: 11.1, then 11.2, 11.3, and 11.4.
4. **Shared:** 1.4 and 1.5 (B). 2.2 to 2.8 (alternating leads per task). 3.1 to 3.3 (A). 2.9 to 2.11. Pass Gates 1 and 2.
5. **In parallel with step 4:**
   - Developer A: 5.3 to 5.5 once draft 2.5 and 2.3 exist.
   - Developer B: 11.5 to 11.7 once draft 2.7 exists.
6. **Checkpoint 4:** both developers approve contracts v1, then bring their feature branches up to date with `develop` (G-1).
7. **Developer A, on `feature/dev-a-pipeline-intelligence`:**
   1. 6.1, 6.2, 7.1, 8.1, 9.1, 9.8, 14.1, 15.1.
   2. Then the 6.x, 7.x, 8.x, and 9.x chains, then 10.x.
   3. Then 14.2, 14.3, 15.2, 15.3, and finally 15.4 with the real RAG.
8. **Developer B, on `feature/dev-b-knowledge-rag`:**
   1. 12.1, 12.6, 16.1, 17.1.
   2. Then the 12.x chain, then 13.x.
   3. Then 16.2, 16.3, 17.2 to 17.6, and finally 16.4 with the real RAG.
9. **Shared leads, whenever capacity allows:** 20.x (A), 21.x (B), 22.x (B), 23.1 to 23.6 (A), 25.x (A), 26.x (A), 27.x (B), all with fakes.
10. **Checkpoint 19.** Then 23.7 and 23.8, checkpoint 24, 28.1, 29.x, checkpoint 30, 31.x, and checkpoint 32.

### Readiness Verdict

The plan is **ready to begin Phase 1 once Gate 0 is approved** and the repository state is confirmed. It is **ready for parallel Developer A and Developer B implementation once checkpoint 4 is passed** (Gate 2 approved, contracts v1 merged). No other blocking issues remain. All remaining open decisions are attached to specific gates and tasks.

## Notes

- This plan creates no code. Each task is executed only after explicit approval, starting with Phase 1.
- Dataset tasks (5.x, 11.x) describe what to prepare. The datasets are not generated as part of planning.
- No task modifies the investigated repository, executes retrieved content, deploys, or rolls back. 29.5 verifies this statically.
- Every property test uses Hypothesis with at least 100 examples and is tagged `Feature: buildsage-requirements, Property N: <title>`.
- Optional tasks (8.3, 25.5, 28.2, 29.9) can be skipped without breaking any Must requirement. 25.5 covers the Could requirement FR-20.9.
- Waves give the earliest possible start. Shared leads may schedule Phase 4 and 5 tasks later, as long as the dependencies are respected.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "1.3", "1.6", "1.7", "2.1", "2.12", "5.1", "11.1"] },
    { "id": 2, "tasks": ["1.4", "2.2", "2.4", "5.2", "11.2", "11.3"] },
    { "id": 3, "tasks": ["1.5", "2.3", "2.5", "3.1", "3.2", "11.4"] },
    { "id": 4, "tasks": ["2.6", "3.3", "5.3", "5.4"] },
    { "id": 5, "tasks": ["2.7", "5.5"] },
    { "id": 6, "tasks": ["2.8", "11.5"] },
    { "id": 7, "tasks": ["2.9", "2.10", "2.11", "11.6"] },
    { "id": 8, "tasks": ["4", "11.7"] },
    { "id": 9, "tasks": ["6.1", "6.2", "7.1", "8.1", "9.1", "9.8", "12.1", "12.6", "14.1", "15.1", "16.1", "17.1", "20.1", "21.1", "23.1", "25.1", "26.1", "27.1"] },
    { "id": 10, "tasks": ["6.3", "6.4", "6.6", "7.2", "7.4", "9.2", "9.3", "12.2", "12.4", "14.2", "15.2", "16.2", "17.2", "20.2", "21.2", "23.2", "25.2", "25.3", "26.3", "27.2", "27.3", "27.5"] },
    { "id": 11, "tasks": ["6.5", "7.3", "7.6", "9.4", "12.3", "12.5", "14.3", "15.3", "16.3", "17.3", "17.4", "17.5", "17.6", "18.1", "18.2", "20.3", "20.4", "20.5", "21.3", "22.1", "23.3", "25.4", "25.5", "26.4"] },
    { "id": 12, "tasks": ["7.5", "7.7", "8.2", "9.5", "12.7", "21.4", "22.2", "22.3", "22.4", "23.4", "23.5", "23.6", "26.2", "27.4"] },
    { "id": 13, "tasks": ["6.7", "8.3", "8.4", "9.6", "9.7", "12.8", "12.9", "13.1", "26.5", "27.6"] },
    { "id": 14, "tasks": ["9.9", "13.2", "13.3", "13.4", "26.6"] },
    { "id": 15, "tasks": ["9.10", "10.1", "10.2", "13.5", "16.4", "26.7"] },
    { "id": 16, "tasks": ["10.3", "10.4", "29.4"] },
    { "id": 17, "tasks": ["10.5", "15.4"] },
    { "id": 18, "tasks": ["19"] },
    { "id": 19, "tasks": ["23.7"] },
    { "id": 20, "tasks": ["23.8", "28.1"] },
    { "id": 21, "tasks": ["24", "28.2", "29.5"] },
    { "id": 22, "tasks": ["29.1"] },
    { "id": 23, "tasks": ["29.2", "29.3", "29.6"] },
    { "id": 24, "tasks": ["29.7", "29.8", "29.9"] },
    { "id": 25, "tasks": ["30"] },
    { "id": 26, "tasks": ["31.1", "31.2", "31.3", "31.4"] },
    { "id": 27, "tasks": ["31.5"] },
    { "id": 28, "tasks": ["32"] }
  ]
}
```
