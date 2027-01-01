# BuildSage decision record (Phase 1)

This file records the decisions that Phase 1 depends on, who approved them and what is still
provisional. The approved SRS, design and steering documents are unchanged, except for the Q-16
terminology edit in `.kiro/steering/05-ai-rag-agent-principles.md`.

Status values: **Approved** (final for the MVP), **Provisional** (approved for now, to be confirmed
by evaluation), **Pending** (not decided).

## Approved

| ID | Decision |
|---|---|
| OD-1 | Python 3.12, pinned to 3.12.10 (`.python-version`, `requires-python = ">=3.12,<3.13"`) |
| OD-2 | `uv` with a lockfile. The dependency list approved here is the **Phase 1 foundation** only. Runtime: `pydantic`, `pydantic-settings`, `httpx`. Dev: `pytest`, `hypothesis`, `ruff`, `mypy`. Versions are pinned in `pyproject.toml` and `uv.lock`. It is **not** the complete dependency list of the final application: the other technologies of the approved stack (LangGraph, FastAPI, Streamlit, ChromaDB, Sentence Transformers, and any YAML or code-parser library) are added in the phase that needs them, each with a pinned version and the approval of both developers. Nothing of that kind is installed now. |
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

## Ready for joint review

| ID | Status |
|---|---|
| OD-5 | **Contracts v1 is implemented and ready for joint review. It is not formally frozen.** The schema version stays 1.0. The contracts are frozen only after Developer A and Developer B have each reviewed the actual files in `src/buildsage/contracts/` and explicitly approved them. The contract decisions below describe what the files currently contain. |

## Provisional

| ID | Decision | Pending |
|---|---|---|
| OD-7 | `BAAI/bge-small-en-v1.5` (Sentence Transformers model id) for **both** RAG systems. Each RAG has its own setting (`CODE_EMBEDDING_MODEL`, `KNOWLEDGE_EMBEDDING_MODEL`) and its own index directory. Phase 1 stores only the name: nothing downloads or loads the model. | Retrieval evaluation (tasks 10.5 and 13.5). This is **not** an evaluation result. |
| OD-12, Q-15 | Default size limits and timeouts in `common/settings.py` (log bytes, file bytes, segments per job, jobs per investigation, step budget, GitHub, LLM, health-check and node timeouts, retries, backoff, prompt budget). All are configurable through environment variables and documented in `.env.example`. No other module defines one. | Measurement after the first end-to-end run |

## Contract decisions (Phase 1 review, part of OD-5, pending the joint review above)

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

## Phase 2, Developer B (Knowledge RAG): proposals that need joint approval

| Topic | Proposal | Status |
|---|---|---|
| Dependencies (OD-2) | `chromadb==1.5.9` as a runtime dependency. `sentence-transformers==6.3.0` as the optional extra `knowledge-embeddings` (CPU, loaded lazily), so CI and offline tests stay light. Both are in the approved stack. `pyproject.toml` and `uv.lock` are shared files. | **Needs Developer A's review** |
| Document format (Q-8) | JSON front matter between `---` lines, parsed with the standard library, so no YAML library is needed. See `knowledge_base/FORMAT.md`. | **Needs approval** (task 11.1) |
| Embedding model (OD-7) | Still **provisional**. A first evaluation on the synthetic dataset gives bge-small recall@5 0.969 and all-MiniLM-L6-v2 0.984 at their own best thresholds, with bge-small ahead on precision (0.786 against 0.610) and on the width of the usable threshold range. The dataset is small and synthetic, so this is not a final choice. | Provisional, evaluation in `evaluation/knowledge_rag/README.md` |
| Thresholds (OD-11) | Proposed `KNOWLEDGE_TAU_REL=0.76` and `KNOWLEDGE_TAU_CONF=0.87` for bge-small. Not applied. Unset means the production retriever refuses to start. | **Needs approval** |
| Collection strategy | One ChromaDB collection (`buildsage_knowledge`) with a `doc_type` filter, as the design recommends. | Proposed |
| Deprecated documents | Excluded by default through a retriever option, because the shared `KnowledgeFilters` has no `deprecated` field. | Proposed |
| `doc_type` and categories | Front matter `guide`, `failure_pattern` and `incident` map to the contract's `doc` and `incident`. A document with several categories reports one category per result (the one matching the filter, else its first). | See the integration issues in the Phase 2 report |

## Phase 3, Developer B (Knowledge Retrieval and Fix Recommendation agents): proposals that need joint approval

These are behaviors the tasks and design leave open. They are implemented, tested, and can be changed.

| Topic | Proposal | Status |
|---|---|---|
| Unsupported or unclassified job (KRA) | No knowledge retrieval. The output is `ok` with one uncited "not searched" finding, following the OD-18 recommendation (b). | Proposed, depends on OD-18 |
| Partial retrieval failure (KRA) | Any `error` response among the agent's queries makes the output `failed` (FR-13.6). No knowledge is reported from a search that only partly ran. | Proposed |
| "No relevant knowledge" finding (KRA) | A finding with no citation and status `unverified_possibility`, because the evidence validator would exclude an uncited `confirmed_observation` (P19). The contract has no "process note" kind of finding. | Proposed; see the contract proposal on process findings |
| Conflicts (KRA) | Every pair of distinct cause groups is reported as a conflict. The model only supplies the wording. A group's cause is kept only when one of its excerpts states it. | Proposed |
| Unsupported or unclassified job (FRA) | No evidence-backed output, `insufficient_evidence` with what is needed, and no LLM call (OD-18 recommendation). | Proposed, depends on OD-18 |
| Empty evidence view (FRA) | `insufficient_evidence` with what is needed, and no LLM call. | Proposed |
| Missing verification step (FRA guard) | The recommendation is dropped. Nothing is added to fill the gap (design: "decided during contracts"). | Proposed |
| `confirmed_observation` on a recommendation (FRA guard) | Lowered to `evidence_supported_hypothesis`, then checked like any other recommendation. | Proposed |
| Unsafe text (FRA guard) | A recommendation with a destructive command or an injection phrase (deny-list) is dropped. A second line of defense after prompt framing. | Proposed |
| Conflicting knowledge (FRA guard) | Recommendations that cite opposite sides of a knowledge conflict are always grouped as alternatives. | Proposed |
| Recommendation evaluation (17.6) | The offline run answers with a deterministic reference draft built from the scenario. It measures the agent and its guard. Model quality needs the `--llm ollama` run. | Proposed |
| Knowledge index metadata write (Windows) | The atomic replace of `index_meta*.json` retries on `PermissionError` (WinError 32: an antivirus or indexer holds the new file) and fails as a typed `IndexBuildError` after the last try. The two values are in `KnowledgeRagConfig`, because this is a local file-system wait, not a network retry (OD-12). Moving them into `Settings` is an option if both developers prefer it. `code_rag/index.py` uses the same replace pattern. | Proposed |

## Still pending

OD-8 to OD-10, OD-14, OD-15, OD-18 to OD-20, Q-1, Q-4 to Q-9 and Q-11 to Q-14 stay open. The
repository archive download of `GitHubClient` waits for OD-19.
