# Task 23.7 integration handoff (for Developer B)

For Developer B; nothing here is approved by this document. It describes what the code in
`src/buildsage/orchestration/` and `src/buildsage/validation/` does today and what 23.7 needs from
tasks 21.3 (synthesizer) and 22.1 (report builder). Proposals are marked as such.

## 1. Before 23.7 can start

Task 23.7 depends on 23.3, 19, 20.2, 21.3 and 22.1.

| Need | State when this was written |
|---|---|
| 23.3 graph, routing, wrapper, state | Implemented (Developer A). Tests in `tests/orchestration/` |
| 20.2 evidence validator | Done |
| Checkpoint 19 (I-2, all four agents with stubs and with their owner's real RAG) | Open |
| 21.3 synthesizer (`synthesize_root_causes`) | Open (B) |
| 22.1 report builder (`generate_report`) | Open (B) |

## 2. Node contract

`NODE_SPECS` in `graph.py` is the only source for what a node may read and write. The wrapper
passes a node only its `reads` slice and rejects any returned key outside `writes` with an
`orchestration.undeclared_write` error (the node's writes are then discarded). Nodes never write
`step_records`, `errors` or `step_count`. The wrapper owns them.

| Node | Reads | Writes | Must set |
|---|---|---|---|
| `synthesize_root_causes` | `jobs`, `classifications`, `evidence`, `errors`, `missing_logs`, `run`, `log_analysis`, `code_investigation`, `knowledge` | `synthesis` | A `SynthesisOutput` with one `per_job` entry per investigated job. It also runs when there are no jobs or no usable log (see section 6), so it must accept empty inputs and return a valid, possibly empty, `SynthesisOutput` |
| `recommend_fixes` | the synthesis reads plus `synthesis` | `fixes` (agent output key) | `dict[job_id, AgentOutput[FixRecommendationOutput]]`. Runs only when a supported or ambiguous job exists and `evidence` is not empty (`route_to_fix`, Q-3) |
| `validate_evidence` | synthesis reads plus `synthesis`, `fixes` | `validated`, `validation_summary` | `ValidatedClaims` and `ValidationSummary` from `validate(...)` (section 4) |
| `generate_report` | synthesis reads plus `synthesis`, `fixes`, `validated`, `validation_summary`, `step_records`, `processed` | `report`, `status` | `report`, and `status`: `completed`, or `completed_partial` when the report is partial (`InvestigationStatus`). The wrapper does not set `status` |
| `persist_investigation` | `investigation_id`, `request`, `run`, `report`, `status`, `errors`, `step_records` | `status` | The final `status`. This node is Developer A's (task 25 persistence). The 23.7 adapter may leave it as a no-op until then |
| `finalize_error` | `investigation_id`, `request`, `run`, `errors` | `status` | `failed`. Used only for failures before run data exists (invalid request, run not found, run did not fail) |

If a node raises, the wrapper records an `ErrorInfo`, a `StepRecord` with status `failed`, and
discards that node's writes. For agent nodes (`agent_output_key` set) it writes a failed
`AgentOutput` for every job. `generate_report` must therefore cope with missing keys
(`synthesis`, `fixes`, `validated` absent) and build a partial report from what exists.

## 3. Partial status

The builder must call `partial_status(state)` (`orchestration/partial.py`) and must not recompute
it. It returns `(partial, failed_components)`. The components are the names of executed steps whose
`StepRecord.status` is `failed` or `degraded`. Map them to `InvestigationReport.partial` and
`InvestigationReport.failed_components`. The contract rejects `failed_components` with
`partial=False`.

Step budget: a node refused because `step_count` reached the limit leaves an `ErrorInfo` with code
`orchestration.step_budget_exceeded` and no `StepRecord`. `partial_status` cannot see it, and
`ErrorInfo` has no field that names the node. Rule for the builder:

```python
partial, failed = partial_status(state)
budget_cut = any(e.code == "orchestration.step_budget_exceeded" for e in state.get("errors", ()))
partial = partial or budget_cut
```

When `budget_cut` is true, set `partial=True`, add a note to `limits_applied` that the
investigation was cut short by the step budget (design: "Step budget exceeded"), and do not invent
a component name. `failed_components` may then be empty while `partial` is true. Agent nodes that
were refused also carry a `failed` `AgentOutput` with the budget `ErrorInfo` in `error`, which the
per-job sections can use. The last three steps of the budget are reserved for `validate_evidence`,
`generate_report` and `persist_investigation` (`CLOSING_STEP_RESERVE`), so the report can still
run.

## 4. Validator wiring

`validate(claims, registry, *, code_outputs=(), insufficient_job_ids=()) -> ValidationResult`
in `validation/validator.py`.

1. Build the registry from all evidence first. The `evidence` key of the state holds log evidence
   (from preprocessing) and whatever the adapters registered. Code evidence does not arrive by
   itself: `CodeInvestigationAgent.run_with_evidence(...)` returns a `CodeInvestigationResult`
   whose `evidence` tuple holds the code `EvidenceItem`s the output cites. The `investigate_code`
   adapter must return them in its `evidence` update. Likewise
   `KnowledgeRetrievalAgent.run_with_evidence(...)` returns `(output, evidence_items)`, and the
   `retrieve_knowledge` adapter must return those items in `evidence`. The `evidence` reducer
   merges by ID and raises on the same ID with different content.
   Use `EvidenceRegistry.from_items(items, tau_rel_by_source=...)` (`tau_rel` applies to code and
   knowledge items only) and pass the registry to `validate`.
2. Build `ValidatedClaims(findings=..., root_causes=..., fix_recommendations=...)` from the
   agent outputs, the synthesis and the fix outputs. These are draft claims.
3. Pass `insufficient_job_ids` = jobs whose `JobSynthesis.insufficient_evidence` is set. Root causes
   of those jobs are capped at `unverified_possibility`.
4. Pass `code_outputs` = the `CodeInvestigationOutput` of each job, so locations are checked.
5. Use the result: `result.claims` (survivors), `result.summary` (one entry per input claim),
   `result.code_outputs` (invalid locations removed). Surface `result.location_problems` and
   `result.duplicates` in the report (for example in `limits_applied` or the summary notes).
   They are not errors and nothing is raised. The report must use `result.code_outputs`, not the raw
   code outputs.
6. The report's `evidence` must hold every evidence item that a surviving citation resolves to.

## 5. Adapter inputs that need the registry

`CodeInvestigationInput.evidence_view` (schema 1.2, LOG items only) is filled by the
`investigate_code` adapter. Pass the LOG evidence items of the job's upstream log findings:
take the evidence IDs cited by that job's `LogAnalysisOutput.findings`, and call
`registry.view(evidence_ids=ids, source_types=[SourceType.LOG])`, then `.as_tuple()`. The contract
rejects non-LOG items and duplicate IDs. With an empty view the agent does not restrict log
citations.

`FixRecommendationInput.evidence_view` is the registry entries the other inputs refer to. The agent
may cite only these. `root_causes` is optional (Q-3), and the absent inputs are listed in
`missing_inputs`. The adapter passes `classification` and whatever of `log_output`, `code_output`,
`knowledge_output` and the job's slice of the synthesis exists.

## 6. Job-collection failure (clarification)

A failure of `collect_jobs_and_logs` after the run is loaded gives a partial report, not
`finalize_error` (FR-15.7 and the design failure table). `route_after_collect` sends a run without
jobs to `synthesize_root_causes`. The error is recorded, the step record has status `failed`, and
`partial_status` lists `collect_jobs_and_logs`. Consequence for 21.3 and 22.1: synthesis and the
report must handle a state with `run` set and no `jobs`, `processed` or `classifications`. The
report's "What failed" section comes from the run metadata, and the other sections are
`unavailable_due_to_failure`. The design diagram was corrected, and the decision is recorded in
`docs/decisions.md` under "Orchestration clarifications" as pending Developer B's acknowledgement.
The test is `test_job_collection_failure_gives_partial_report_not_finalize_error`.

## 7. Who writes what in 23.7

Developer B (adapters):
- `retrieve_knowledge`: builds a `KnowledgeRetrievalInput` per supported or ambiguous job, calls
  `KnowledgeRetrievalAgent.run_with_evidence`, returns `{"knowledge": {job_id: output}, "evidence": {id: item}}`.
  It wraps the Knowledge RAG retriever and registers it through `knowledge_rag/registration.py`.
- `recommend_fixes`: builds a `FixRecommendationInput` per job and calls `FixRecommendationAgent.run`.
  Returns `{"fixes": {job_id: output}}`.
- `synthesize_root_causes` (21.3) and `generate_report` (22.1) as node functions with the contracts
  of section 2.

Developer A (adapters):
- `validate_request`, `fetch_run`, `collect_jobs_and_logs`, `preprocess_logs`, `classify_failures`.
- `analyze_logs` (Log Analysis Agent) and `investigate_code` (Code Investigation Agent and Code RAG,
  including `run_with_evidence` and the `evidence_view` of section 5).
- `join_evidence`, `validate_evidence` (section 4), `persist_investigation`, `finalize_error`.
- Composing the node map and calling `build_graph(nodes, settings)`. `build_graph` rejects a missing
  or unknown node name.

Both agents return `AgentOutput` and never raise. The wrapper still converts an exception into a
failed output, so an adapter does not need its own try/except.
