# Handoff: Task 21 (root-cause synthesis) and Task 22 (report generation)

Status: **plan only, not started.** Both tasks are Shared, **lead Developer B, reviewer Developer A**
(tasks.md). Written against `main` at `71166ea`. Nothing here is approved until Developer A agrees;
open points are marked **Decision needed**.

## 1. Scope

| Task | Files (tasks.md) | Responsibility |
|---|---|---|
| 21.1 | `src/buildsage/synthesis/assembly.py` | Per job: group findings by error signature, collect `supports` and `contradicts` citations. Run level: cross-job links only when evidence links the jobs. |
| 21.2 | `src/buildsage/synthesis/rules.py` | Ordinal `SupportLevel`, insufficient-evidence rule, status caps, conflict groups with distinguishing evidence, unverified candidates moved to "possibilities to investigate", below-threshold results ignored. |
| 21.3 | `src/buildsage/synthesis/synthesizer.py`, `prompts/v1.md` | Optional LLM phrasing of candidate statements and distinguishing evidence, with an ID whitelist. LLM failure: deterministic assembly, marked degraded, after bounded retries. |
| 21.4 | `tests/synthesis/test_scenarios.py` | Scenario tests (see section 4). |
| 22.1 | `src/buildsage/reporting/builder.py` | `InvestigationReport`: eight sections per job plus the run summary, availability and missing explanations, findings grouped by status, two recommendation groups, resolved references, validation summary, partial flag, failed components, applied limits, explicit ambiguous / unsupported / unclassified states, final redaction pass. |
| 22.2 | `src/buildsage/reporting/markdown.py` | Pure function from report JSON to Markdown. Untrusted text in fenced blocks, fence-breaking content escaped. |
| 22.3 | `tests/reporting/test_report_evidence_property.py` | Property 23. |
| 22.4 | `tests/reporting/test_report_completeness_property.py` | Property 24. |

Out of scope: orchestration and node wiring (task 23), persistence, API and UI.

## 2. Contracts and interfaces to reuse (no change needed)

| Need | Contract (`src/buildsage/contracts/`) |
|---|---|
| Synthesis input, one per job | `synthesis.SynthesisInput` (`job_id`, `classification`, optional `log_output`, `code_output`, `knowledge_output`, `evidence_view`) |
| Synthesis output, run level | `findings.SynthesisOutput` (`per_job: JobSynthesis`, `cross_job_links: CrossJobLink`, `conflicts: RootCauseConflict`, `limitations`) |
| Candidates | `findings.RootCause` (status, `SupportLevel`, citations, `distinguishing_evidence`, `conflict_group`), `InsufficientEvidence(missing)` |
| Validated claims | `report.ValidatedClaims`, `report.ValidationSummary`, `report.ValidationEntry` (produced by task 20) |
| Report | `report.InvestigationReport`, `JobReport`, `RunSummary`, `ReportSection`, `ReportSectionKey` (the eight keys, fixed order), `SECTION_QUESTIONS` |
| Agent outputs | `agents.*Output` in `AgentOutput` envelopes (status, limitations, missing inputs, errors) |
| LLM | `protocols.LLMClient`, `common.prompting.PromptFramer`, `testing.fake_llm.FakeLLMClient` |
| Fixtures | `datasets/dev_b/mocks/*` (classification, log, code, knowledge, synthesis and evidence view per category), `contracts.testing.factories` |

Reuse the agent pattern from the Knowledge Retrieval and Fix Recommendation agents: a local draft
schema for the LLM, a deterministic guard, `degraded` or `failed` typed outputs, never raise.

## 3. Dependencies on Task 20 (evidence validation, lead A)

| Dependency | Why |
|---|---|
| 20.1 registry and per-agent view | Synthesis reads `SynthesisInput.evidence_view`. The registry's below-threshold rule decides which retrieved items exist at all (design: "never registered"). |
| 20.2 validator | Report generation (22.1) consumes only validated claims and the `ValidationSummary`. Synthesis runs before validation. The validator's root-cause guard (step 7) and dependent-claim rule (step 6) must agree with synthesis on where unverified candidates go. |
| Validator behaviour | My positions T20-1 to T20-8 (see the Task 20 review). 22.1 can be built against a fake validator output, but its property tests need the real rules to be final. |

**Task 20 is not on any branch yet** (checked at `71166ea`), so 22.1 to 22.4 are blocked for real
integration. 21.1 and 21.2 do not depend on Task 20, but they wait for Q-4 (see section 7).

## 4. Required tests

| Task | Tests |
|---|---|
| 21.1 | Unit: grouping per signature on the 11.5 mocks for all five categories; `supports` and `contradicts` collection; a cross-job link only with shared evidence; no link without it. |
| 21.2 | Unit: every row of the support-level table; low-confidence retrieval caps at `weak`; the insufficient-evidence rule (no log `confirmed_observation`, or no supported hypothesis, gives `InsufficientEvidence`); `confirmed_observation` only when the cause appears verbatim; unverified candidates moved out; below-threshold items ignored. |
| 21.3 | `FakeLLMClient` in every mode: valid, malicious (fabricated IDs discarded, no status raised), invalid and schema-violating (bounded retries, then deterministic fallback, degraded), timeout and unavailable. Output always a valid `SynthesisOutput`. Add synthesis to the 18.1 totality suite and the 18.2 injection suite. |
| 21.4 | Scenarios: conflicting sources, insufficient evidence, several plausible causes, log only (code branch failed), multiple jobs with and without links. |
| 22.1 | Unit: every input missing in turn never fails; ambiguous, unsupported and unclassified never get a single category; partial flag and failed components; redaction pass. |
| 22.2 | Snapshot per scenario; eight headings in order; an injection fixture with fence-breaking text and forged delimiters. |
| 22.3 | Property 23, at least 100 generated validated states. |
| 22.4 | Property 24, at least 100 generated states with arbitrary failed steps. |

## 5. Acceptance criteria (from tasks.md and design)

* 21: no root cause is asserted without the required evidence; output is always a valid
  `SynthesisOutput`; an `unverified_possibility` is never a root cause (FR-16.16); conflicts are kept
  with distinguishing evidence (FR-16.9, FR-16.11); support levels are ordinal, never percentages
  (FR-17.7); the scenarios in 21.4 pass.
* 22: the report never fails on missing inputs; eight sections in order, each `answered` or with a
  non-empty `missing`; Properties 23 and 24 hold; Markdown is deterministic and keeps untrusted text
  inside escaped fences.
* Both: strict mypy, ruff, no Developer A module imported outside the agreed shared packages,
  reviewed by Developer A.

## 6. Decisions to resolve first

| # | Decision | Recommendation (proposal, not approved) |
|---|---|---|
| H-1 | Q-4 synthesis method | Hybrid, as the design recommends: deterministic assembly and guards, LLM only for phrasing. |
| H-2 | Q-10 multiple failed jobs | Option (c): one investigation per run, per-job sections plus a run summary. The contracts already have this shape. |
| H-3 | OD-13 report format | JSON canonical, Markdown rendered from it (already listed as approved in decisions.md). |
| H-4 | Cross-job `needs` links | **Contract gap.** No contract carries job dependencies, and the GitHub jobs API does not return `needs` (it lives in the workflow file). For the MVP: link jobs only by shared error signature with shared evidence; defer `needs` edges. Adding them later is an additive contract change. |
| H-5 | Where unverified candidates go | **Settled by the frozen contract.** The `JobSynthesis` docstring (contracts v1): "`root_causes` holds every candidate, including `unverified_possibility` ones. The validator moves those to 'possibilities to investigate'." Synthesis keeps them; the validator (step 7) moves them. Note: the 21.2 wording in tasks.md ("unverified candidates moved") disagrees; the contract wins. |
| H-6 | τ_conf (OD-11) | Synthesis caps knowledge support at `weak` for `low_confidence` retrieval. With τ_conf 0.87, 14 of 16 answered held-out queries are low confidence, so knowledge could almost never raise support. Decide τ_conf (proposed about 0.82) before tuning the support table. |
| H-7 | Retry ownership for synthesis | `llm_max_retries` is applied inside the LLM client. Synthesis adds no second retry loop. |
| H-8 | Task 20 behaviours T20-1 to T20-8 | Agree with Developer A before 22.3, because Property 23 depends on them. |

## 7. Readiness (checked at `71166ea`, no later commits or open pull requests)

| Item | Recorded status | Source |
|---|---|---|
| H-1 Q-4 synthesis method | **Pending** | decisions.md: "Q-4 to Q-7 ... stay open" |
| H-2 Q-10 multiple jobs | Approved | decisions.md approved table |
| H-3 OD-13 report format | Approved | decisions.md approved table |
| H-4 `needs` links | **Not recorded** (contract gap) | no contract field; GitHub jobs API has no `needs` |
| H-5 unverified candidates | Settled | `JobSynthesis` docstring, contracts v1 |
| H-6 τ_conf | **Pending** (provisional 0.87) | decisions.md provisional table; held-out results |
| H-7 retries | Design fact, no decision needed | `OllamaLLMClient` applies `llm_max_retries` |
| H-8 Task 20 behaviours | **Pending** | no Task 20 document or code on any branch |
| Q-2 ordinal support level (21.2 prereq) | Approved | decisions.md approved table |

| Subtask | Ready? | Blocker |
|---|---|---|
| 21.1 | **No** | Q-4 is a listed prerequisite and still open. Cross-job links also need H-4 (signature-only proposal). |
| 21.2 | **No** | Depends on 21.1. The support-level table is a design proposal, tuned by evaluation, and τ_conf (H-6) affects the `weak` cap. |
| 21.3 | No | 21.2 and Q-4. |
| 21.4 | **Inputs prepared** | The scenario inputs below exist. The tests themselves need 21.3. |
| 22.1 to 22.4 | No | 20.2 and 21.2. Plan and integration requirements below. |

## 8. Prepared independently: 21.4 scenario inputs

`datasets/dev_b/synthesis/*.json`, generated by `datasets/dev_b/generate_fixtures.py`
(`build_synthesis_scenarios`). Built only from frozen contracts (`SynthesisInput`), so they do not
depend on how Q-4 is decided. Each file has `inputs` (one `SynthesisInput` per job), `expect` and a
`basis` naming the requirement or rule behind each expectation. Expectations that rest on a design
proposal say so.

| Scenario | Expectation | Basis |
|---|---|---|
| `conflicting-sources` | both candidates kept, conflict stated, both knowledge items cited | FR-16.9, FR-16.11 |
| `insufficient-no-log` | insufficient evidence, no root cause | insufficient-evidence rule (FR-16.2) |
| `insufficient-unverified-log` | insufficient evidence, no root cause | same |
| `several-plausible-causes` | at least two candidates with distinguishing evidence, no conflict | FR-16.10 |
| `log-only-code-failed` | not insufficient, support at most `weak` | 21.4; support table is a **proposal** |
| `multi-job-shared-signature` | cross-job link | 21.1 with H-4 (signature only) |
| `multi-job-unrelated` | no cross-job link | 21.1 |
| `fabricated-upstream-citation` | fabricated ID never cited, the fabricated statement never stated; the genuine log observation still gives a root cause (not insufficient) | 21.3 guard |

Tests in `tests/datasets/test_dev_b_dataset.py` check that every input parses, that each input
cites only its own evidence view (the fabricated ID only in its scenario), that the multi-job
scenarios share or do not share a signature and evidence as stated, that the fabricated scenario
keeps a genuine confirmed observation, that knowledge findings from "Causes" sections do not claim
a fix, and that the committed files equal the generator output.

The two multi-job scenarios use the approved run-unique agent IDs (section 14):
`log.llm.<job_id>.1`, `code.observation.<job_id>.1` and `knowledge.doc.<job_id>.<n>`. The six
single-job scenarios keep the short mock IDs (`f-log-1`, ...), which cannot collide within one job.

Fixture review corrections (before any commit): the fabricated scenario originally had no genuine
log observation, so the insufficient-evidence rule alone would have hidden a synthesizer that
trusts the fabricated ID; knowledge findings in `conflicting-sources` and
`several-plausible-causes` said "states a fix" for items taken from "Causes" sections.

## 9. Task 22 preparation: test plan and integration requirements

### What 22.1 needs from other tasks

| Input | From | Status |
|---|---|---|
| `ValidatedClaims`, `ValidationSummary` | 20.2 validator | missing |
| Registry lookup to resolve citations into `EvidenceItem`s | 20.1 registry | missing |
| `SynthesisOutput` | 21.2 / 21.3 | blocked (Q-4) |
| Agent envelopes (status, limitations, errors) | agents, state | available |
| `InvestigationState` (`step_records`, `errors`, `missing_logs`, classifications) | contracts v1 | available |

Integration requirements the builder relies on (to agree with Developer A):

1. The validator returns claims in a stable order and never returns an `unsupported_conclusion`
   claim outside the summary (Property 23).
2. Every citation in a validated claim resolves in the registry (T20-1); the report copies the
   cited `EvidenceItem`s into `InvestigationReport.evidence`.
3. `partial` and `failed_components` come from `StepRecord`s with status `failed` or `degraded`
   (Property 25 is checked at the graph level, task 23).
4. Unverified root causes arrive already moved by the validator (H-5), so the builder only places
   them into `possibilities_to_investigate`.

### Test plan

| Test | Cases |
|---|---|
| 22.1 unit | Each input missing in turn (no synthesis, no validation, failed agents, missing logs); ambiguous, unsupported and unclassified classifications; knowledge "no relevant knowledge" and "not searched" findings shown as process notes, not causes; both recommendation groups; validation summary copied; redaction pass over every text field. |
| 22.2 snapshot | One snapshot per 21.4 scenario and per 11.6 recommendation scenario; eight headings in `ReportSectionKey` order; determinism (render twice, same bytes). |
| 22.2 injection | Fence-breaking text (three backticks, `~~~`), forged `<<DATA` and `<<END` markers, HTML and script tags, and the 18.2 attack catalogue (`tests/security/injection.py`) inside findings and excerpts. |
| 22.3 property | Property 23 over generated validated states, reusing the contract strategies and the 18.2 grounding check. |
| 22.4 property | Property 24 over generated states with arbitrary failed steps. |

## 10. Coordination tracker (no change made; none approved by me alone)

| Item | State |
|---|---|
| OD-10 topology and state | Pending. Proposal: design graph with in-node iteration over jobs. |
| OD-2 dependencies | Recorded as approved (PR #9, no review on record). |
| OD-18 option (b) | Classifier part recorded; the agent behaviour (no knowledge retrieval or fixes for unsupported failures) is in the Phase 3 proposals table, pending. |
| OD-11 τ_conf | Pending; proposal about 0.82 from the held-out evaluation. |
| `KnowledgeRef` part field | Proposal, not recorded in decisions.md. Affects evidence ID derivation. |
| `KnowledgeFilters` additions | Proposal, not recorded. |
| Empty-index semantics | Proposal, not recorded. |
| `process_note` finding kind | Proposal, not recorded. |
| Oversized-log tail | Developer A's contract proposal, pending both. |
| Cross-job links by shared signature | Proposal (H-4), not recorded. |
| Run-unique claim IDs (job-scoped) | Accepted by A (via the user); both parts implemented, uncommitted; to be recorded in decisions.md. |

## 11. Task 21 implementation mapping (hybrid; not started)

Nothing here is implemented. The whole section assumes **Q-4 = hybrid**. Each row is labelled:

* **[contract]**: required by a frozen contract validator or docstring; holds whatever Q-4 decides.
* **[approved]**: an approved decision or requirement (FR-16.x, Q-2, Q-10).
* **[proposal]**: a design proposal or an unapproved item (named).
* **[Q-4]**: exists only under the hybrid method.

### Inputs

`tuple[SynthesisInput, ...]` (one per failed job) and an `LLMClient`. Synthesis reads only each
job's `evidence_view`, never the registry or another job's view. Retrieval confidence comes from
`KnowledgeRetrievalOutput.retrieval_status` (`low_confidence`), so synthesis needs no τ_conf
setting: τ_conf is applied by the retriever.

### Stages

| Stage | Module | Kind | What it does | Basis |
|---|---|---|---|---|
| S1 admit | `assembly.py` | deterministic | Drop every citation whose ID is not in the job's `evidence_view`; record each drop in `limitations`. | [approved] FR-16 grounding; 21.3 guard |
| S2 signature | `assembly.py` | deterministic | Signature = category + normalized `LogFacts.exception_type` (else first error message) + failed test names. | [proposal] H-4 |
| S3 candidates | `assembly.py` | deterministic | One candidate per knowledge `CauseGroup`, one from the code hypothesis, one from the log observation when nothing else exists; each keeps the `supports` and `contradicts` citations behind it. | [proposal] design 21.1 |
| S4 grouping | `assembly.py` | deterministic | Candidates from groups in a `KnowledgeConflict` share a `conflict_group` and produce a `RootCauseConflict` (at least 2 IDs). Others stay separate with `distinguishing_evidence`. | [contract] `RootCauseConflict`; [approved] FR-16.9 to 16.11 |
| S5 support and status | `rules.py` | deterministic | Ordinal `SupportLevel`; support table; `weak` cap for `low_confidence`; status never above its sources; insufficient-evidence rule; with `insufficient_evidence`, all candidates unverified. | [approved] Q-2; [contract] `JobSynthesis`; [proposal] table values and H-6 |
| S6 cross-job | `assembly.py` | deterministic | Link only when signatures are equal **and** the views share an evidence ID; `CrossJobLink.evidence_ids` = the intersection. | [contract] `CrossJobLink` (2 or more jobs, 1 or more IDs); [proposal] H-4 rule |
| S7 phrasing | `synthesizer.py` | **LLM** | Rewords `statement` and `distinguishing_evidence` only, via a local draft schema. IDs, citations, status, support and groups are copied from S5, never taken from the draft. | [Q-4] |
| S8 guard and fallback | `synthesizer.py` | deterministic | Reject draft text that mentions an evidence ID outside the whitelist; use the S5 statement instead. On LLM failure, return the S5 output marked `degraded`. No retry loop of its own (H-7). | [Q-4]; [approved] agent pattern |

Stages S1 to S6 and S8's fallback do not depend on Q-4. If Q-4 were decided "deterministic only",
S7 and S8 drop out; if "LLM only", S3 to S5 become guards on an LLM draft. Under hybrid or
deterministic, **S1 to S6 are the first code to write**, and they are unchanged between the two.

### Frozen contract requirements (hold regardless of Q-4)

* `SynthesisOutput.per_job` has one `JobSynthesis` per input job.
* `JobSynthesis.root_causes` keeps unverified candidates; the validator moves them (H-5, docstring).
* With `insufficient_evidence` set, every candidate is `unverified_possibility`.
* `RootCause.job_ids` non-empty; `CrossJobLink` needs 2 or more jobs and 1 or more evidence IDs;
  `RootCauseConflict` needs 2 or more root cause IDs.
* Support is a `SupportLevel`, never a percentage (FR-17.7).

### Tests per stage

| Stage | Tests |
|---|---|
| S1 | Unknown ID dropped and recorded; `fabricated-upstream-citation` scenario. |
| S2 | Normalization (whitespace, casing, line numbers stripped); two jobs with the same exception and different tests give different signatures. |
| S3 | One candidate per cause group on the 11.5 mocks for all five categories; `several-plausible-causes`. |
| S4 | With and without `KnowledgeConflict`; `conflicting-sources`. |
| S5 | Every support-table row; `weak` cap from `retrieval_status`; both insufficient-evidence triggers (`insufficient-no-log`, `insufficient-unverified-log`); `log-only-code-failed`. |
| S6 | `multi-job-shared-signature`, `multi-job-unrelated`; equal signature without shared evidence gives no link. |
| S7/S8 | `FakeLLMClient` valid, malicious (foreign IDs, raised status), invalid, schema-violating, timeout, unavailable; add synthesis to the 18.1 totality and 18.2 injection suites. |
| All | Property: output parses; every cited ID is in that job's view; no status above its sources; S7 never changes IDs, status or support (identical to an identity phraser). |

### Missing interfaces for Task 21

| Gap | Proposal |
|---|---|
| Synthesizer entry point | `RootCauseSynthesizer(llm, framer).run(AgentInput[tuple[SynthesisInput, ...]]) -> AgentOutput[SynthesisOutput]`, never raises. The agent envelope is generic, so no contract change; the exact input wrapping is for A (task 23 node). |
| Who builds `SynthesisInput` | The task 23 node, from the registry views of 20.1. No interface yet. |
| Root cause ID scheme | `rc.<job_id>.<n>`; see section 12 (per-job IDs collide). |

## 12. Task 22 integration design

### Interfaces needed from Tasks 20 and 21

No validator or registry interface exists in `contracts/` yet. Names are proposals for
Developer A.

| From | Needed | Notes |
|---|---|---|
| 20.1 registry | Evidence lookup | `InvestigationState.evidence` (already `dict[EvidenceId, EvidenceItem]`) is enough; no new interface. |
| 20.2 validator | `(ValidatedClaims, ValidationSummary)`, deterministic, stable order | Inputs are A's choice. |
| 20.2 validator | Unverified root causes identifiable | Status `unverified_possibility` is the marker (`JobReport` already enforces it); no new field. |
| 21 synthesis | `SynthesisOutput` plus `degraded` status in the envelope | For `partial` and `failed_components`. |

### Finding: per-job claim IDs collide across jobs (verified)

Every agent numbers its claims per job: `fix.1` (Fix Recommendation guard), `knowledge.doc.1`,
`knowledge.conflict.1`, `log.llm.1`, `code.observation.1`. A scratch run of the real Fix
Recommendation Agent on two jobs (2002, 2003) gave `fix.1` for both. Putting both into one
run-level `ValidationSummary` raises `a claim has more than one validation entry`, because the
contract requires `(claim_kind, claim_id)` to be unique. Q-10 (approved) puts all jobs in one
investigation, so **any run with two failed jobs and one claim each breaks the validator's output
contract** unless IDs are made run-unique. Findings still know their job (`job_id`), fixes do not.

### Fix-to-job mapping: options

| Option | Change | Verdict |
|---|---|---|
| (a) Map by `recommendation_id` from `state.fixes[job_id]` | Builder only | **Unsafe as is**: IDs repeat per job, so the map is ambiguous. |
| (b) Map through `addresses_root_cause_id` to `RootCause.job_ids` | Builder only | Incomplete: unlinked fixes have no job, and a cross-job root cause gives several jobs. |
| (c) Job-scoped IDs at each producer (`fix.<job_id>.<n>`, `knowledge.doc.<job_id>.<n>`, `rc.<job_id>.<n>`, and A's log and code IDs) | Agent code only; IDs stay within `IDENTIFIER_PATTERN` (128 chars) | Makes IDs run-unique by construction. Each owner changes their own agents. |
| (d) Validator prefixes IDs only inside `ValidationEntry` | Validator only | Entry IDs no longer equal claim IDs; every consumer must re-derive them. Fragile. |
| (e) Add `job_id` to `ValidationEntry` and `FixRecommendation` | Contract 1.2, breaking for the uniqueness rule | Cleanest model, but a contract change that (c) makes unnecessary. |

**Recommendation: (c) plus (a) as a checked map.**

1. Each producer emits job-scoped IDs (B: Fix Recommendation and Knowledge Retrieval agents, and
   synthesis from the start; A: Log Analysis and Code Investigation agents). No contract change.
2. The builder builds `recommendation_id -> job_id` from `state.fixes` (the authority; it never
   parses the ID string) and checks that each validated fix maps to exactly one job.
3. Fail safe: a validated fix that maps to no job or to several is left out of the job sections
   and recorded in `limits_applied`; it is never guessed. A contract test asserts run-unique IDs
   across a two-job run for every agent.

This needs Developer A's agreement because it changes A's agents and the validator relies on it.
I have not changed any agent.

## 13. Decision handoff for Developer A

Nothing below is approved. Approved items (Q-2, Q-10, OD-13) are not listed again.

| # | Item | Proposal | Needed from A |
|---|---|---|---|
| 1 | Q-4 synthesis method | Hybrid (section 11). Blocks 21.1 to 21.3. | Decision. |
| 2 | H-4 cross-job links | Equal signature **and** shared evidence; no `needs` edges in the MVP. | Agree; confirm the registry gives one evidence ID for the same code location across jobs (content-derived IDs suggest yes). |
| 3 | τ_conf (OD-11) | About 0.82 instead of provisional 0.87; τ_rel stays 0.76. At 0.87, 14 of 16 answered held-out queries are low confidence; at 0.82, 4. | Decision. |
| 4 | OD-10 topology | Design graph with in-node iteration over jobs; per-job `Send` later without a contract change. | Decision. |
| 5 | OD-18 option (b) | No knowledge retrieval and no fixes for unsupported or unclassified failures (already in the B agents). | Decision, so it can be recorded. |
| 6 | Contract 1.2 proposals | `KnowledgeFilters` additions with `document_kind` and `categories` metadata; empty-index semantics (`index.empty`); `process_note` finding kind; `KnowledgeRef` part field. | Review as one contract PR; the part field changes evidence ID derivation. |
| 7 | Task 20 behaviours | T20-1 to T20-8 as given in the Task 20 review. | Confirm in the Task 20 design; Property 23 depends on them. |
| 8 | Task 20 interface names | Section 12 table. | Names and signatures. |
| 9 | **Run-unique claim IDs** (new, section 12; B plan in section 14) | Job-scoped IDs at each producer; builder uses a checked map. | Agree and confirm the exact format, including fixed-name IDs; A changes the Log Analysis and Code Investigation IDs, B changes its agents. |

Remaining Task 20 dependencies for B: 20.1 registry and per-agent views (to build
`SynthesisInput`), 20.2 validator (all of 22.1), and the Task 20 design document. Checked on
every remote branch and in the pull request list after `git fetch`: only an empty
`src/buildsage/validation/__init__.py` exists, and the last pull request is #10.

## 14. Run-unique claim IDs (approved; Developer B part implemented, uncommitted)

Status: Developer A accepted the rule (communicated by the user; not yet in `decisions.md`) and
implemented `log.llm.<job_id>.<n>`, `code.observation.<job_id>.<n>`, `code.llm.<job_id>.<n>` and
`code.no_relevant_code.<job_id>` on A's branch (uncommitted, not visible here). Rule-based
`log.<segment_id>.<rule>` stays unchanged. Developer B implemented:

| Agent | IDs |
|---|---|
| Fix Recommendation (`guard.fix_id`) | `fix.<job_id>.<n>`; `alt.<n>` unchanged (not a validated claim) |
| Knowledge Retrieval (`agent.knowledge_claim_id`) | `knowledge.doc.<job_id>.<n>`, `knowledge.conflict.<job_id>.<n>`, `knowledge.not_searched.<job_id>`, `knowledge.no_query.<job_id>`, `knowledge.none_found.<job_id>`; `kg.<n>` cause groups and query IDs unchanged (not validated claims) |

Regression tests: `tests/agents/fix_recommendation/test_run_unique_ids.py`,
`tests/agents/knowledge_retrieval/test_run_unique_ids.py` (jobs 2002 and 2003, including one
run-level `ValidationSummary` over both agents). The two multi-job synthesis fixtures now use the
agent formats; the other six are byte-identical. The plan below is kept as the record.

### Current ID sources in Developer B code (verified at `1de3dfa`)

| Location | Current ID | Job available as | Proposed (pending A) |
|---|---|---|---|
| `agents/fix_recommendation/guard.py:300` (`guard_recommendations`) | `fix.<n>`, numbered over evidence-backed then unverified, in draft order | `payload.classification.job_id` | `fix.<job_id>.<n>` |
| `agents/knowledge_retrieval/agent.py:195` (`document_finding`) | `knowledge.doc.<n>` | `job_id` argument | `knowledge.doc.<job_id>.<n>` |
| `agents/knowledge_retrieval/agent.py:379` (`conflict_findings`) | `knowledge.conflict.<n>` | `job_id` argument | `knowledge.conflict.<job_id>.<n>` |
| `agents/knowledge_retrieval/agent.py:476, 488, 504` (`process_finding`) | fixed `knowledge.not_searched`, `knowledge.no_query`, `knowledge.none_found` | `job_id` argument | **Open:** these collide too. Proposal: `knowledge.not_searched.<job_id>` etc. |
| `agents/fix_recommendation/guard.py:375` (`_alternatives`) | `alt.<n>` | `payload.classification.job_id` | Not a validated claim (`claim_kind` is finding, root cause or fix) and not in `JobReport`; leave unchanged unless A wants it scoped. |

All proposed IDs match `IDENTIFIER_PATTERN` (`^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`); the
longest, `knowledge.conflict.<11-digit job>.<n>`, is about 35 characters. Numbering stays
positional, so outputs remain deterministic for the same input.

### Consumers that depend on these IDs

| Consumer | Dependency | Change needed |
|---|---|---|
| `tests/agents/fix_recommendation/test_guard.py:36, 186, 187, 208, 222` | exact `fix.1`, `fix.2`, `fix.3` | update to `fix.<job_id>.<n>` using the factory job ID |
| `tests/agents/knowledge_retrieval/test_agent.py:139, 161`, `test_agent_stub.py:114` | prefix `knowledge.doc.` / `knowledge.conflict` | none (prefixes kept) |
| `tests/agents/fix_recommendation/test_guard_property.py`, `test_scenarios.py` | alternatives reference existing IDs | none |
| `tests/knowledge_rag/test_recommendation_eval.py` | builds its own `fix.1` outputs; the harness does not read agent IDs | none |
| `tests/security/*` | iterates findings, no ID format | none |
| `agents/fix_recommendation/README.md:40`, `guard.py:29` docstring | document `fix.1` | update text |
| Tracked fixtures (`datasets/`, `evaluation/results/`) | none contain agent-generated IDs | none |
| `datasets/dev_b/synthesis/multi-job-*.json` (untracked) | generator IDs `f-log-1`, `f-code-1`, `f-kb-<n>` repeated in both jobs | regenerate with the agreed scheme (generator change only); the other six files have one job and stay unchanged |

### Steps once A agrees

1. Guard: `rec_id = f"fix.{payload.classification.job_id}.{n}"`; knowledge: add the job to the
   three ID builders. No contract change.
2. Update the five exact-ID assertions and the two docs.
3. Regression tests (new, B's folders only): run each agent with the real code for jobs 2002 and
   2003 on otherwise identical inputs; assert IDs are disjoint, every ID contains its job, every
   finding's `job_id` matches, citations still resolve in each job's view, and a second run gives
   identical IDs. Build one `ValidationSummary` from both jobs' IDs to show the contract accepts it.
4. Regenerate only the two multi-job synthesis fixtures; check the other six are byte-identical and
   the generator-equality test passes.

### Questions for Developer A (beyond "agree or not")

* Format for fixed-name IDs (`knowledge.not_searched`, A's `code.no_relevant_code`): suffix the job?
* A's rule-based log IDs `log.<segment_id>.<rule>` (`log_analysis/prepare.py:424`) already look
  run-unique: `segment_id` is `derive_evidence_id` of a `LogRef` that contains the job
  (`contracts/pipeline.py:269, 339`). Confirm they can stay as they are; only `log.llm.<n>`,
  `code.observation.<n>`, `code.llm.<n>` and `code.no_relevant_code` would need the job.
* Should `alt.<n>` be scoped as well, for consistency?

## 15. Real-LLM recommendation evaluation (still blocked)

Prerequisites: explicit user permission to install Ollama (free, local) and pull `qwen2.5:3b`
(about 2 GB); Ollama answering at `OLLAMA_BASE_URL` (default `http://localhost:11434`).

```powershell
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_recommendation_eval --llm ollama
```

Unverified until then: prompt quality with a real model, recommendation relevance (the offline
0.43 measures a fixed reference draft), guard behaviour on real drafts, and CPU latency.
