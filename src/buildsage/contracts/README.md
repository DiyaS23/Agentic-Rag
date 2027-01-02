# contracts

**Responsibility.** The only interface between Developer A's and Developer B's packages: Pydantic
models, enumerations, protocols, the schema version, and the shared fakes and stubs. Everything that
crosses a module, agent, API or storage boundary is a model from this package.

**Owner.** Shared. Changes need a PR approved by both developers (see `CONTRIBUTING.md`).

| Module | Contents |
|---|---|
| `version.py` | `SCHEMA_VERSION` (1.2) |
| `enums.py` | `FailureCategory` (exactly five), `EpistemicStatus` (three values), `ValidationOutcome`, ... |
| `evidence.py` | `EvidenceReference` union (`LogRef`, `CodeRef`, `KnowledgeRef`), `EvidenceItem`, `Citation`, `derive_evidence_id` |
| `retrieval.py` | `RetrievalQuery`, `RetrievalResult`, `RetrievalResponse`, filters, the `Retriever` protocol |
| `protocols.py` | `GitHubClient`, `SourceProvider`, `Embedder`, `LLMClient`, `CodeLookup`, `CodeIndexer` |
| `pipeline.py` | `RepositoryRef`, `WorkflowRun`, `FailedJob`, `PipelineLog`, `LogSegment`, `FailureClassification`, `LogFacts`, ... |
| `agents.py`, `findings.py` | `AgentInput[T]`, `AgentOutput[U]`, the four agents' input and output models, claims |
| `synthesis.py`, `report.py`, `observability.py` | synthesis input, validation summary, `InvestigationReport`, draft `InvestigationState`, `ErrorInfo`, `StepRecord` |
| `testing/` | `FakeLLMClient`, `FakeEmbedder`, `FakeGitHubClient`, `StubCodeRetriever`, `StubKnowledgeRetriever`, fixture factories |

**Rules.** Models are frozen and forbid extra fields. Sequences are tuples. The validators enforce
structural invariants only. The evidence rules (excluding or downgrading unsupported claims) belong
to the deterministic evidence validator, which must be able to receive invalid drafts.

**Evidence IDs** come from the whole reference (run, job, step, original lines, log hash, or file,
commit and lines, or document and section), never from content alone. Content hashes only check
integrity. `ProcessedLog.line_index` maps normalized lines to original lines.

**Jobs.** `GitHubClient.list_jobs` returns `WorkflowJob` (any outcome). The collector keeps the
failures and builds `FailedJob.from_workflow_job(job)`.

**Archives.** `GitHubClient.download_repository_archive(repository, ref, max_bytes=...)` (schema
1.1, OD-19) returns the gzip tarball at `ref`, read-only, at most `max_bytes + 1` bytes. The Code
RAG GitHub archive source extracts it with safety checks.

**Log evidence view.** `CodeInvestigationInput.evidence_view` (schema 1.2, optional, default empty)
holds the registered LOG `EvidenceItem`s behind `log_output`. Only log items, unique IDs. When it is
non-empty the Code Investigation Agent drops every log ID that is not in it, in every role. When it
is empty (legacy callers) that check is not possible, so orchestration must pass it.

**Synchronous protocols.** Calls block. The API must run them off FastAPI's event loop (worker
thread, thread pool or a plain `def` endpoint). See `docs/decisions.md`.

**Independence.** `testing.factories.make_fix_recommendation_input(absent=...)` builds a complete
`FixRecommendationInput` without importing any Developer A code.

**Test.** `uv run pytest tests/contracts`. The suite covers the JSON round trip of every model,
the retrieval contract and determinism properties for every registered retriever, and the
import-boundary check.
