# BuildSage decision record

This file records the decisions the project depends on, who approved them and what is still
provisional. The approved SRS, design and steering documents are unchanged, except for the Q-16
terminology edit in `.kiro/steering/05-ai-rag-agent-principles.md`. Phase 2 entries (OD-5 freeze,
the dependency decisions and the approvals below) were added during Phase 2.

Status values: **Approved** (final for the MVP), **Provisional** (approved for now, to be confirmed
by evaluation), **Pending** (not decided).

## Approved

| ID | Decision |
|---|---|
| OD-1 | Python 3.12, pinned to 3.12.10 (`.python-version`, `requires-python = ">=3.12,<3.13"`) |
| OD-2 | `uv` with a lockfile. Phase 1 foundation: runtime `pydantic`, `pydantic-settings`, `httpx`. Dev: `pytest`, `hypothesis`, `ruff`, `mypy`. **Phase 2, approved by both developers:** `chromadb==1.5.9` as a runtime dependency, and `sentence-transformers==6.3.0` as the optional extra `knowledge-embeddings`. The extra keeps that name and is shared by both RAGs (Code RAG reuses it). PyTorch stays on the default PyPI index for now. A CPU-only index for Linux is a later, separate change. The tree-sitter packages of OD-9 are also approved, with versions pinned by task 9.4. Versions are pinned in `pyproject.toml` and `uv.lock`. **Phase 3, approved by both developers:** `langgraph` as a pinned runtime dependency (the version is pinned in `pyproject.toml`). Still not installed: FastAPI and Streamlit. Each is added in the phase that needs it, with a pinned version and the approval of both developers. |
| OD-3 | Ruff for lint and format. mypy strict for `contracts` and `common`. |
| OD-4 | The directory layout and ownership map of `design.md` and `tasks.md` |
| OD-6 | `qwen2.5:3b` default, `qwen2.5:1.5b` low-RAM fallback, both configurable |
| OD-11 | `tau_rel` and `tau_conf` stay configurable, with no hardcoded value |
| OD-13 | JSON is the canonical report format |
| OD-16 | Redaction by exact configured values and by patterns |
| OD-17 | CI runs lint, type check and tests excluding the `ollama` and `eval` markers |
| Q-2 | Ordinal `SupportLevel` (`strong`, `moderate`, `weak`, `none`) |
| Q-3 | Fix agent runs after synthesis. `root_causes` is optional in `FixRecommendationInput`. |
| Q-10 | Per-job report sections plus a run summary |
| Q-16 | Three `EpistemicStatus` values. `unsupported_conclusion` is a separate `ValidationOutcome`. |
| OD-8 | Code RAG language scope: Java structure parsing, plus fallback line-window chunks for build, configuration, container and workflow files (task 9.3). Approved retroactively by both developers. |
| OD-9 | Java structure extraction with `tree-sitter` and `tree-sitter-java` (both MIT, prebuilt wheels). `javalang` is rejected. The parser code stays in `code_rag/`. Approved by both developers. |
| OD-12 | The default limits in `common/settings.py`, as used by task 6.6, are approved retroactively. Their values stay provisional (see below). |
| OD-18 | A failure outside the five categories is reported as unsupported (task 8.2). Approved retroactively by both developers. |
| OD-19 | Investigated source code is fetched read-only through a REST tarball download (`GET /repos/{owner}/{repo}/tarball/{ref}`) with `httpx`, extracted with checks for traversal, symlinks, size and file count. It adds a `GitHubClient` operation, a contract change under G-6: `SCHEMA_VERSION` goes from 1.0 to 1.1. Task 9.2 implements it. Approved by both developers. |
| Q-8 | Knowledge documents use JSON front matter between `---` lines, parsed with the standard library (`knowledge_base/FORMAT.md`). Approved by both developers. |
| Q-9 | Developer A owns the Code Retrieval Component (task 15.1, already merged). Approved retroactively. |
| Q-11 | github.com repositories reachable with the configured token. Approved retroactively (task 6.1). |
| Q-12 | The log collector (task 6.6) writes the raw bytes unmodified to a caller-provided `LogSink` and returns a handle with SHA-256, size and truncation facts. It does not decide where logs live, and no persistence of raw logs exists yet. The storage choice belongs to the persistence work (OD-14). Approved retroactively. |
| Q-14 | The code index is built on demand when an investigation needs it and cached per (repository, commit SHA). One ChromaDB collection per repository and SHA, through `ensure_index(repo, sha, source)`. Approved by both developers. |
| Shared changes | The test-isolation fix for `tests/common/test_review_corrections.py` and adding `evaluation/` to the CI mypy run (done by later tasks). Approved by both developers. |
| Task 9.8 design | A shared `Embedder` adapter in `src/buildsage/common/embedding.py`, used by Code RAG through `code_rag/embedding.py`. Developer B's `knowledge_rag/embedding.py` is unchanged, and B may switch to the common adapter later. Approved by both developers. |
| OD-10 | Orchestration topology, as recommended in the design: one LangGraph graph as in `design.md`. Code investigation and knowledge retrieval run as parallel branches that write disjoint state keys. Per-job iteration happens inside the nodes, with no per-job `Send` subgraph, capped by `max_jobs_per_investigation`. State lives in memory for one investigation: no LangGraph checkpointer and no new database. Results are persisted to SQLite by task 25 at the end, as the design says. Approved by both developers. |
| Contract additions (G-6) | Additive `CodeInvestigationInput.evidence_view` (LOG items only). `SCHEMA_VERSION` 1.2. Approved by both developers. |
| Task 20 decisions | Unknown evidence IDs exclude the claim. The validator downgrades `supports` citations on unverified fix recommendations to `context`. `insufficient_job_ids` stays a validator parameter (no contract change). The summary has one entry per input claim. D3: the validator excludes later duplicate claim IDs (first occurrence wins) and records why in `ValidationResult.duplicates` (no contract change). Approved by both developers. |
| OD-5 | **Contracts v1 is frozen (schema version 1.0).** Both developers reviewed the files in `src/buildsage/contracts/` and explicitly approved them, as confirmed by the project owner when Phase 2 started (checkpoint 4). Any change now follows the contract change process (G-6): a dedicated PR touching only `contracts/`, approval from both developers, and a `SCHEMA_VERSION` bump for breaking changes. |

## Provisional

| ID | Decision | Pending |
|---|---|---|
| OD-7 | `BAAI/bge-small-en-v1.5` (Sentence Transformers model id) for **both** RAG systems. Each RAG has its own setting (`CODE_EMBEDDING_MODEL`, `KNOWLEDGE_EMBEDDING_MODEL`) and its own index directory. Phase 1 stores only the name: nothing downloads or loads the model. | Retrieval evaluation (tasks 10.5 and 13.5). This is **not** an evaluation result. |
| OD-11 | Knowledge thresholds `KNOWLEDGE_TAU_REL=0.76` and `KNOWLEDGE_TAU_CONF=0.87` for bge-small, approved as **provisional** by both developers. The Code RAG values stay pending until task 10.5. Neither is applied as a default while unset. | Evaluation (13.5 and 10.5) |
| OD-12, Q-15 | Default size limits and timeouts in `common/settings.py` (log bytes, file bytes, segments per job, jobs per investigation, step budget, GitHub, LLM, health-check and node timeouts, retries, backoff, prompt budget). All are configurable through environment variables and documented in `.env.example`. No other module defines one. | Measurement after the first end-to-end run |

## Contract decisions (Phase 1 review, part of OD-5, approved with contracts v1)

| Topic | Decision |
|---|---|
| Evidence ID | Derived from the whole reference, never from content alone. A `LogRef` holds the workflow run, job, step, original line range and the SHA-256 of the raw log. Identical text at another place has another ID. `content_hash` and `log_sha256` check integrity and identify content. They are not IDs. |
| `LogSegment` | Carries `run_id`, `job_id`, `step_name`, original line range and `log_sha256`. |
| `CodeLocation.evidence_id` | Required. `CodeInvestigationOutput.location_problems(registry)` reports a location whose evidence is unknown, not code, for another path, or whose lines fall outside the cited range. The evidence validator and the agent guard call it. |
| Fix recommendations | `no_direct_evidence` is valid only with `unverified_possibility` and no `supports` citation. `FixRecommendationOutput.insufficient_evidence` needs `evidence_needed` and excludes `evidence_backed` items. Every recommendation has at least one verification step. A recommendation is never `confirmed_observation`. |
| Code RAG support | `CodeLookupQuery`, `IndexBuildResult` and `SourceFileInfo` use only shared and Code-RAG-side types. |
| `ProcessedLog` | Keeps the normalized line index (`line_index`: original line of each normalized line). `line_count` is extra metadata and equals `len(line_index)`. Segment end lines must be in the index. |
| Jobs | `WorkflowJob` is the general record (any status or conclusion). `GitHubClient.list_jobs` returns it. `FailedJob.from_workflow_job` builds the failed-job record, and `FailedJob.conclusion` is always `failure`. |
| Synchronous protocols | Approved. Blocking calls must never run on FastAPI's event loop. The API runs investigations in a background worker thread, and short calls through a thread pool or a plain `def` endpoint. |
| Permissive models | Claims that break the evidence rules can be constructed, so the deterministic validator can receive and reject them. The validator enforces the evidence rules. Models enforce structure only. |
| Synthesis types | `RootCause`, `InsufficientEvidence` and `SynthesisOutput` are defined in `findings.py` and re-exported from `synthesis.py`, to avoid an import cycle. |
| Retriever registration, production | The running application discovers the real retrievers through `buildsage.common.retriever_registry.discover_retrievers()`. Developer A owns `src/buildsage/code_rag/registration.py`. Developer B owns `src/buildsage/knowledge_rag/registration.py`. Each defines `register(registrar)`, and its registrar can only register that RAG's source type. Neither developer edits the other's module or the shared registry. Registration is cheap: the factory builds the retriever when the application asks for it. Both modules exist as placeholders that register nothing until Phase 2. |
| Retriever registration, tests | `tests/code_rag/contract_registration.py` (A) and `tests/knowledge_rag/contract_registration.py` (B) are **test-only**. They feed the shared contract suites through `tests/contracts/retriever_registry.py`, which discovers them. The application never imports them, and production code never imports `tests`. Test and production registration are separate. |
| CODEOWNERS | Placeholders `@DEV_A_GITHUB_HANDLE` and `@DEV_B_GITHUB_HANDLE` until real handles are known. Ownership rules cannot be relied on before they are replaced. |
| Cross-job claim IDs | Every agent includes the job ID in the claim IDs it generates: `<prefix>.<job_id>.<n>` (for example `log.llm.2002.1`, `code.observation.2002.1`, `code.llm.2002.1`, `code.no_relevant_code.2002`), so IDs are unique across a complete multi-job run. No contract change: `Identifier` keeps its pattern and its 128-character limit. The report builder maps fixes to jobs from the per-job outputs, never by parsing IDs, checks that each validated fix belongs to exactly one job, and excludes ambiguous mappings with an entry in `limits_applied`. The validator's D3 rule (exclude a later duplicate claim ID, see Task 20 decisions) stays as a safety net but must no longer trigger in normal multi-job runs. Proposed by Developer B, accepted by Developer A. Status: **Approved by both developers**. |

## Phase 2, Developer B (Knowledge RAG)

| Topic | Decision | Status |
|---|---|---|
| Dependencies (OD-2) | See OD-2 in the approved table. | Approved by both developers |
| Document format (Q-8) | JSON front matter, see the approved table. | Approved by both developers |
| Embedding model (OD-7) | Stays **provisional**. A first evaluation on the synthetic dataset gives bge-small recall@5 0.969 and all-MiniLM-L6-v2 0.984 at their own best thresholds, with bge-small ahead on precision (0.786 against 0.610) and on the width of the usable threshold range. The dataset is small and synthetic, so this is not a final choice. | Provisional, evaluation in `evaluation/knowledge_rag/README.md` |
| Thresholds (OD-11) | `0.76` and `0.87`, **provisional**, see the provisional table. | Provisional |
| Collection strategy | One ChromaDB collection (`buildsage_knowledge`) with a `doc_type` filter. | Proposed by Developer B, accepted by Developer A's review, confirmed by both developers |
| Deprecated documents | Excluded by default through a retriever option, because the shared `KnowledgeFilters` has no `deprecated` field. | Proposed by Developer B, accepted by Developer A's review, confirmed by both developers |
| `doc_type` and categories | Front matter `guide`, `failure_pattern` and `incident` map to the contract's `doc` and `incident`. A document with several categories reports one category per result (the one matching the filter, else its first). | Proposed by Developer B, accepted by Developer A's review, confirmed by both developers |

## Phase 2 dependency decisions

| ID | Decision | Status |
|---|---|---|
| OD-2 (ChromaDB, Sentence Transformers) | Approved, see the approved table. Embedded `PersistentClient`, no server. CPU only, no GPU. | Approved |
| OD-7 | `BAAI/bge-small-en-v1.5` (MIT, about 33M parameters, 384 dimensions) for both RAGs, compared with `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) in 10.5 and 13.5. No model that needs `trust_remote_code`. Development uses `FakeEmbedder`. | Provisional |
| OD-9, OD-19, OD-8, Q-14 | Approved, see the approved table. | Approved |

## Contract change proposals (Pending, raised during Phase 2)

| Proposal | Problem | Proposed change | Approval needed |
|---|---|---|---|
| Tail of oversized logs | `GitHubClient.download_job_log` returns the raw bytes and the client stops after `max_log_bytes + 1`. For a log larger than the limit, the job and log collector (task 6.6) keeps a head window and a "tail" window of that prefix, not of the real log. Failure lines at the end of a very large log are therefore lost. The truncation is recorded honestly (`truncated`, `kept_ranges`). | Add a read-only operation that returns the head and the tail of a job log plus its total size (streamed, keeping only the two windows), or a ranged download. This adds a method to the shared `GitHubClient` protocol and `FakeGitHubClient`. | Both developers (G-6 contract change, `SCHEMA_VERSION` minor bump) |
| Process-note finding kind | The contract has no "process note" finding kind. The KRA reports "no relevant knowledge" as an uncited `unverified_possibility` finding, which is a workaround. | Add an explicit process-note finding kind that needs no citation and is not a claim about the failure. | Both developers (G-6 contract change, `SCHEMA_VERSION` minor bump) |

## Phase 3, Developer B (Knowledge Retrieval and Fix Recommendation agents): proposals that need joint approval

These are behaviors the tasks and design leave open. They are implemented, tested, and can be changed.

| Topic | Proposal | Status |
|---|---|---|
| Unsupported or unclassified job (KRA) | No knowledge retrieval. The output is `ok` with one uncited "not searched" finding, following the OD-18 recommendation (b). | Proposed, depends on OD-18 |
| Partial retrieval failure (KRA) | Any `error` response among the agent's queries makes the output `failed` (FR-13.6). No knowledge is reported from a search that only partly ran. | Proposed |
| "No relevant knowledge" finding (KRA) | A finding with no citation and status `unverified_possibility`, because the evidence validator would exclude an uncited `confirmed_observation` (P19). The contract has no "process note" kind of finding. | Proposed; see the process-note finding proposal in the contract change proposals |
| Conflicts (KRA) | Every pair of distinct cause groups is reported as a conflict. The model only supplies the wording. A group's cause is kept only when one of its excerpts states it. | Proposed |
| Unsupported or unclassified job (FRA) | No evidence-backed output, `insufficient_evidence` with what is needed, and no LLM call (OD-18 recommendation). | Proposed, depends on OD-18 |
| Empty evidence view (FRA) | `insufficient_evidence` with what is needed, and no LLM call. | Proposed |
| Missing verification step (FRA guard) | The recommendation is dropped. Nothing is added to fill the gap (design: "decided during contracts"). | Proposed |
| `confirmed_observation` on a recommendation (FRA guard) | Lowered to `evidence_supported_hypothesis`, then checked like any other recommendation. | Proposed |
| Unsafe text (FRA guard) | A recommendation with a destructive command or an injection phrase (deny-list) is dropped. A second line of defense after prompt framing. | Proposed |
| Conflicting knowledge (FRA guard) | Recommendations that cite opposite sides of a knowledge conflict are always grouped as alternatives. | Proposed |
| Recommendation evaluation (17.6) | The offline run answers with a deterministic reference draft built from the scenario. It measures the agent and its guard. Model quality needs the `--llm ollama` run. | Proposed |
| Knowledge index metadata write (Windows) | The atomic replace of `index_meta*.json` retries on `PermissionError` (WinError 32: an antivirus or indexer holds the new file) and fails as a typed `IndexBuildError` after the last try. The two values are in `KnowledgeRagConfig`, because this is a local file-system wait, not a network retry (OD-12). Moving them into `Settings` is an option if both developers prefer it. `code_rag/index.py` uses the same replace pattern. | Proposed |

## Orchestration clarifications
| Topic | Clarification | Status |
|---|---|---|
| Job-collection failure after the run is loaded | A failure of `collect_jobs_and_logs` after the run is loaded gives a partial report (FR-15.7, design failure table), not `finalize_error`. The design diagram edge to `finalize_error` is corrected. Resolved by Developer A as a documentation inconsistency. The implemented routing already behaved this way (`route_after_collect`), and `tests/orchestration/test_graph.py` covers it. Developer B to acknowledge. | Clarification, pending Developer B's acknowledgement |
## Still pending

OD-14, OD-15, OD-20, Q-1, Q-4 to Q-7, Q-13 and the Code RAG values of OD-11 stay open.
