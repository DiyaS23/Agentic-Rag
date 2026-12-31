# agents/code_investigation
**Responsibility.** Code Investigation Agent (Developer A, FR-12): connect the log facts of one
failed job to source and test code of the failing commit. It reports relevant locations,
test-to-subject relationships, findings, and mismatches (a location named in the log that is
missing from the index). Read only. It uses the Code-Aware RAG only, never Knowledge RAG code.
| Module | Task | Purpose |
|---|---|---|
| `retrieval.py` | 15.1 | Code Retrieval Component: `plan_queries` (exact lookups first, then semantic queries split by `is_test`, then category queries) and `run_plan` (dedupe, status combination, evidence items) |
| `agent.py` | 15.2 | `CodeInvestigationAgent`: `ensure_index`, retrieval, deterministic output, LLM draft, guard |
| `prompts/v1.md` | 15.2 | versioned system prompt |
**Interface.** `CodeInvestigationAgent(llm, framer, retriever, lookup, indexer, source_for)`.
`run(...)` returns `AgentOutput[CodeInvestigationOutput]` and never raises.
`run_with_evidence(...)` returns `CodeInvestigationResult(output, evidence)`.
**Evidence registration (task 23.7).** Orchestration must register `run_with_evidence().evidence`
in the Evidence Registry BEFORE it validates the output. Otherwise every code citation and every
`CodeLocation.evidence_id` is unknown, and `CodeInvestigationOutput.location_problems(registry)`
reports a problem for each location. `run()` drops the evidence and is for tests and simple callers.
**Behaviour.**
* `CodeIndexer.ensure_index` runs first (Q-14 lifecycle, see `code_rag/README.md`). An index or
  source error gives `failed` with an `ErrorInfo` and no evidence.
* A retrieval status `error` (no result and a failed call) gives `failed`. A failed call next to
  usable results is listed in the limitations.
* No relevant code gives `ok` with a "No relevant code" finding and no LLM call.
* Stack-frame lookups, locations, mismatches, observations and relationships are deterministic.
  If the LLM fails, the output is `degraded` and keeps them. Code facts are observations with
  excerpts. Links to the failure are hypotheses or possibilities.
* The citation whitelist is the set of chunks shown to the model plus the log findings.
**Config.** `CodeRetrievalConfig` (query counts and text bounds). The relevance thresholds belong
to the retriever (OD-11 is pending, see `evaluation/code_rag/README.md`).
**Test.** `uv run pytest tests/agents/code_investigation`. `test_agent_stub.py` uses
`StubCodeRetriever`. `test_agent_real_rag.py` uses the real index, with `FakeEmbedder` in CI and
the real model under the `slow` marker (skipped when the extra or the cached model is missing).
Everything else runs offline with `FakeLLMClient`.
