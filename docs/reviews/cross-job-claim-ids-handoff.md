# Cross-job claim IDs: handoff for Developer B

Status: uncommitted work on `feature/dev-a-pipeline-intelligence` (HEAD 71166ea). Developer A has
**accepted** the decision proposed by Developer B (recorded in `docs/decisions.md`, "Contract
decisions", row "Cross-job claim IDs").

## Decision

Every agent generates claim IDs that are unique across a complete multi-job run by including the
job ID. No contract change: `Identifier` stays `^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`.
Format: `<existing prefix>.<job_id>.<existing counter or suffix>`. Numbering stays 1-based, per job
and in deterministic order.

## Developer A changes

| File | Before | After |
|---|---|---|
| `src/buildsage/agents/log_analysis/agent.py` (~162) | `log.llm.{n}` | `log.llm.{job_id}.{n}` |
| `src/buildsage/agents/code_investigation/agent.py` (~504) | `code.observation.{n}` | `code.observation.{job_id}.{n}` |
| `src/buildsage/agents/code_investigation/agent.py` (~607) | `code.no_relevant_code` | `code.no_relevant_code.{job_id}` |
| `src/buildsage/agents/code_investigation/agent.py` (~687) | `code.llm.{n}` | `code.llm.{job_id}.{n}` |

Unchanged: `log.<segment_id>.<rule.name>` (`agents/log_analysis/prepare.py` ~424). The segment ID is
an evidence ID derived by `derive_evidence_id` from the segment's `LogRef`, and `LogRef` holds
`run_id`, `job_id`, `step_name`, the line range and `log_sha256`. The hash covers the whole
reference, so the same text in another job gets a different segment ID. `LogSegment` also rejects a
`segment_id` that differs from the ID of its own `log_ref`. Example: `log.ev_984dfd5c68b39f0b08f50fa0.unit_test.surefire_errors`.

Nothing else in the two agents generates claim IDs. `CodeRelationship` has no ID field.
Relationships, the guard's LLM findings and the dedupe keys (statement/citation/symbol based, not ID
based) never reference finding IDs, and the deterministic and LLM findings are merged by key, not by
ID. So no other code needed to change.

ID examples: `log.llm.2002.1`, `code.observation.2002.1`, `code.llm.2002.1`,
`code.no_relevant_code.2002`, unchanged `log.<ev_id>.<rule>`. With a 12-digit job ID
(999999999999) the longest generated prefix-plus-job IDs are well under 128 characters, and a test
covers it.

## Tests and results

New: `tests/agents/test_cross_job_claim_ids.py` (8 tests). Both agents run with jobs 2002 and 2003
and otherwise identical inputs, with the existing stub and `FakeLLMClient` fixtures. It checks that
IDs contain the job ID, that the union has no duplicates, that IDs are deterministic across two
runs, that the old-format ID is recovered by removing the job part, that citations, evidence IDs,
relationships and locations are unchanged apart from the ID, the "no relevant code" case for two
jobs, a 12-digit job ID (length at most 128 and the `Identifier` pattern), and that the combined
findings give empty `ValidationResult.duplicates` and a `ValidationSummary` with one entry per
finding.

No existing test, fixture or dataset asserted the old formats (searched `src`, `tests`, `datasets`,
`docs`). No B-owned test is affected.

Results:

- `pytest -q -p no:cacheprovider tests/agents/log_analysis tests/agents/code_investigation tests/agents/test_cross_job_claim_ids.py tests/security tests/contracts/test_agent_totality_property.py tests/test_decision_records.py tests/validation`: 580 passed.
- `ruff check` and `ruff format --check` on the two agent packages and `tests/agents`: clean (40 files formatted).
- `mypy --strict` on the two agent packages: no issues in 6 source files.

## Requirements for Developer B

1. Fix recommendation IDs: `fix.<job>.<n>`. Knowledge retrieval: `knowledge.doc.<job>.<n>`. Apply
   the same rule to every other per-job counter or constant ID in B's agents.
2. Synthesis root-cause IDs must be unique across jobs as well.
3. The report builder maps fixes to jobs from the per-job outputs, never by parsing IDs. It checks
   that each validated fix belongs to exactly one job and excludes ambiguous mappings, with an entry
   in `limits_applied`.
4. The validator's D3 duplicate exclusion stays as a safety net. It must not trigger in normal
   multi-job runs.
5. If any B test asserts an A ID in the old format (`log.llm.<n>`, `code.observation.<n>`,
   `code.llm.<n>`, `code.no_relevant_code`), update it. None was found.
