# Task 20: evidence registry and evidence validator (handoff for Developer B)

Status: uncommitted work on `feature/dev-a-pipeline-intelligence` (HEAD 71166ea). Tasks 20.1 to 20.5
stay **in progress** until Developer B approves. Nobody has approved this work yet. This document is
a self-review by the implementing side, not an approval.

Scope: `src/buildsage/validation/{registry,validator,__init__}.py` and
`tests/validation/{test_registry,test_validator,test_excerpt_property,test_reference_rules_property,test_idempotence_property}.py`.
`.venv/bin/python -m pytest -q -p no:cacheprovider tests/validation` gives 75 passed.
`ruff check`, `ruff format --check` and `mypy` (CI config, `src` only) are clean. The tests
directory is not type-checked by CI, and its helpers are untyped.

The validator logic matches the design's seven steps and FR-16.3 to 16.16. No Critical defect was
found. Two Important findings concern test strength (P18 generator) and a reachable crash on
duplicate claim IDs (section 6).

**Verdict**: decisions (a) to (d) and D3 were approved by both developers and applied, and D1, D2, D4 to D7 are fixed. Open: (e), (f), (g) in section 5, and Developer B's final approval.

## 1. Evidence registry behaviour

API (`registry.py`): `EvidenceRegistry.from_items(items, *, tau_rel_by_source=None)` returns
`(registry, RegistrationReport)`. `registry.with_items(...)` returns a new registry and leaves the
old one unchanged. `registry.view(evidence_ids=None, source_types=None)` returns an `EvidenceView`.
Both classes are read-only `Mapping[str, EvidenceItem]`, so they can be passed to
`CodeInvestigationOutput.location_problems` and to `validate`. `EvidenceView.as_tuple()` gives the
tuple for contract fields such as `evidence_view`.

Merging (`_merge`, registry.py:102). Same ID and same `content_hash` merge into one item that keeps
the highest relevance and the lexicographically smallest `registered_by`. Because `evidence_id` is
derived from the reference and `source_type` from the kind, those are equal by construction, so the
merge does not depend on input order. The report lists such IDs in `merged`, including IDs that were
already registered by an earlier call.

Conflicting duplicates. Same ID with a different `content_hash` raises
`EvidenceValidationError(code="validation.evidence_conflict", details={"evidence_id": ...})`. The
registry never overwrites. The error carries the ID only, never content. Since the registry is
immutable, a failed `with_items` leaves the old registry intact.

Order and immutability. Iteration is sorted by ID. Items are held in a `MappingProxyType`, and the
view is a snapshot (a later `with_items` does not change an existing view).

Below-threshold rejection (`_admission`, registry.py:121). Only `code` and `knowledge` items are
thresholded. An item is rejected when `relevance < tau_rel` (`below_relevance_threshold`) or when
`relevance is None` and a threshold exists (`missing_relevance`). `relevance == tau_rel` is
admitted. Rejected items are listed in `RegistrationReport.rejected` and are not registered, so any
claim citing them is excluded by step 1. Log items are never thresholded. `tau_rel` outside 0..1
raises `validation.invalid_threshold`.

No default thresholds. A source type without an entry in `tau_rel_by_source` admits every item.
Reason: OD-11 (`tau_rel` configurable, no hardcoded value). Only the knowledge values
(`KNOWLEDGE_TAU_REL=0.76`, provisional) exist. The Code RAG value is pending task 10.5. The caller
must read them from settings and pass them in.

## 2. The seven validation steps

`validate(claims, registry, *, code_outputs=(), insufficient_job_ids=())` in `validator.py` is a
pure function. It does not log and never touches the LLM. Steps 1 to 5 are in `_assess` (:134), the
rest in the per-kind helpers.

| Step | Code | Fixture tests (`test_validator.py`) |
|---|---|---|
| 1 Reference existence: any unknown ID, any role, any status, excludes the claim | `_assess` :143 | `test_unknown_citation_excludes_claim`, `test_unknown_non_supporting_citation_still_excludes_unverified`, `test_step_order_unknown_reference_wins_over_missing_support`, `test_empty_registry_excludes_every_cited_claim` |
| 2 Missing support: CO or ESH without a `supports` citation is excluded | :151 | `test_no_supports_citation_excludes`, `test_recommendation_without_support_is_excluded`, `test_step_order_support_check_wins_over_excerpt_downgrade` |
| 3 Excerpt check: CO needs a `supports` citation whose excerpt is in its own evidence; otherwise lowered to ESH | :159, `excerpt_is_contained` :115 | `test_confirmed_with_contained_excerpt_is_accepted`, `test_excerpt_matches_after_whitespace_normalization`, `test_confirmed_without_contained_excerpt_is_downgraded` (None, absent, upper-cased), `test_excerpt_is_checked_against_its_own_cited_evidence`, `test_one_contained_excerpt_among_several_supports_is_enough`, `test_excerpt_on_non_supports_citation_does_not_count`, `test_whitespace_only_excerpt_is_not_contained` |
| 4 Unverified kept, with or without citations | :169 | `test_unverified_possibility_is_kept` (four citation shapes), `test_no_direct_evidence_recommendation_is_kept_unchanged` |
| 5 Monotonicity: final = minimum of the original and every cap | `_lower`, :164 | `test_status_is_never_raised`, `test_recommendation_never_confirmed_even_if_built_without_validation`, P18 |
| 6 Dependent claims: link to a root cause excluded in the same run is set to `None` | `_recommendation` :266 | `test_recommendation_loses_link_to_excluded_root_cause`, `test_recommendation_keeps_link_to_surviving_root_cause` |
| 7 Root-cause guard: a final-UP root cause gets `support_level=none` and stays in `root_causes`; a root cause whose jobs are all in `insufficient_job_ids` is capped at UP | `_root_cause` :221-247 | `test_unverified_root_cause_stays_unverified_with_support_none`, `test_insufficient_evidence_job_caps_root_cause_at_unverified`, `test_insufficient_evidence_for_another_job_does_not_cap`, `test_confirmed_root_cause_is_downgraded_on_bad_excerpt` |

Excerpt normalization (`normalize_excerpt` :110): collapse every Unicode whitespace run to one space
and trim both sides (`" ".join(text.split())`), applied to excerpt and content. Matching is
case-sensitive. This matches the design's "after whitespace normalization" (design.md, Status Rules).
A whitespace-only excerpt never matches.

Extras beyond the seven steps: a fix recommendation is capped at ESH, and an unverified recommendation
with no `supports` citation gets `no_direct_evidence=True`. Code locations are checked with
`CodeInvestigationOutput.location_problems`, invalid locations are dropped from the returned
outputs and listed in `ValidationResult.location_problems`. Output order follows input order.
Outcomes are `accepted`, `downgraded`, `kept_unverified`, `unsupported_conclusion`, one entry per input claim.

## 3. Property-test coverage

The conftest profile gives 100 examples per `@given`. Measured with a throwaway script outside the
repo (one 100-example run each, counts vary by seed).

**P18, `test_excerpt_property.py` (task 20.3), 100 examples.** Generates 1 to 4 knowledge evidence
items with random word content and varied ASCII whitespace, and findings, root causes and fix
recommendations with random statuses and 0 to 4 citations. Excerpts are slices of the cited item,
slices of another item, mutated slices (upper case, extra words), junk, or absent. About 10% of
citations point at an unknown ID. About 14% of examples put the job in `insufficient_job_ids`. The oracle is
an independent regex normalization (`re.sub(r"\s+", " ")`), not the production helper. Assertions:
status never raised, every output CO has a contained supports excerpt, a CO input without one is
lowered, and a CO finding with one is not lowered. Gaps: see D1 in section 6. Only ASCII whitespace
is generated, so the Unicode-whitespace behaviour is untested in properties.

**P19, `test_reference_rules_property.py` (task 20.4), 100 examples.** Symbolic citations (known
index or unknown ID, role, excerpt good/bad/none) are mapped to real citations. `_oracle` (:87)
restates steps 1 to 4 on the symbolic form and shares no code with `validator.py`. It checks outcome,
original and final status, surviving claims, one summary entry per input claim and the four counts.
Not covered by P19: `insufficient_job_ids`, steps 6 and 7, recommendation caps, locations.

**P20, `test_idempotence_property.py` (task 20.5), 150 + 150 + 100 examples.** Three tests:
same input twice gives equal results and inputs are unchanged (JSON snapshot before and after, also
for the registry); `validate(validate(x).claims)` returns the same claims and code outputs, with no
downgraded or excluded entries, and a third pass equals the second; shuffled claim order gives the
same per-claim results. There is no oracle, the assertions are metamorphic. The registry is one
fixed three-item constant (`REGISTRY`, :48), not generated.

Known gaps: D1 and D2 in section 6; Unicode whitespace and non-knowledge evidence types are not generated.

## 4. Error handling and evidence conflicts

`validate` does not raise for bad evidence or duplicate claim IDs (see D3). Bad claims are excluded or lowered and recorded. The registry raises `validation.evidence_conflict` (same ID, different content)
and `validation.invalid_threshold`. The caller (the orchestrator) decides whether an
evidence conflict aborts the run or degrades the step. Nothing is swallowed and nothing is logged here.
Reasons in the summary name evidence IDs and statuses only, never content, and stay within the
1000-character `ValidationEntry.reason` limit (at most 5 IDs are listed).

## 5. Decisions and contract gaps needing Developer B's input

(a) **Unknown IDs exclude the claim.** *Decided by both developers.* Kept as implemented (req 16.4,
design step 1, TS-39). The task 20.2 wording "removed from citations" is superseded.

(b) **Unverified recommendation that keeps a `supports` citation.** *Decided by both developers.*
Applied: the validator changes each `supports` citation to `context`, sets `no_direct_evidence=True`,
keeps status `unverified_possibility` and outcome `kept_unverified`, and notes the change in the entry
reason. Status is never raised. A second pass leaves the result unchanged.

(c) **`insufficient_job_ids`.** *Decided by both developers.* Stays a validator parameter. No contract
change. A root cause is capped only if all its jobs are insufficient. The report generator routes
`unverified_possibility` root causes (with `support_level=none`) to "possibilities to investigate".

(d) **Summary wording.** *Decided by both developers.* One entry per input claim, accepted ones
included. Non-status rewrites are now named in the entry reason (D4).

(e) **Design step 6, second half, not implemented.** Unchanged, argument holds (see module docstring).
**Still open:** B to confirm that reading.

(f) **`missing_relevance` rejection.** **Still open:** confirm that every code and knowledge producer
sets `relevance`.

(g) **Code-output findings and mismatches** are returned as given. Only `result.claims` is
authoritative. **Still open** (documentation only).

## 6. Genuine defects found by this review

No Critical defects. Fixes are suggested only, none applied.

**D1, Important, FIXED (tests).** Original finding: `test_excerpt_property.py:95-165`. The P18 generator rarely
reaches the branch the property is about. Measured: of 98 CO claims over 100 examples, 88 were
excluded (no known `supports` citation), 8 lowered and only 2 accepted as CO. So "an output CO has a
contained excerpt" and "a contained CO is not lowered" are nearly vacuous. Fix: build each claim from a
known valid `supports` citation and then mutate (weight roles toward `supports`, drop unknown IDs
to about 3%), and add `hypothesis.event` or a coverage counter that fails when CO-accepted or CO-downgraded are rare.
Also extend the "not lowered needlessly" check to root causes (only when the job is not insufficient).

*Fix applied* in `tests/validation/test_excerpt_property.py`. Each claim is now built with a valid `supports`
citation (a contiguous word slice of a registered item, with varied whitespace), then one labelled
mutation is drawn: none (weighted 4 of 11), wrong_evidence, altered_excerpt, case_change, missing_excerpt,
role_moved, unknown_id, drop_supports. Worlds have at least two items. The independent `re`-based oracle
and all earlier assertions are unchanged. Added: the "not lowered needlessly" check for root causes (when the job
is not insufficient), `hypothesis.event` labels, and `test_generator_reaches_surviving_and_every_mutation`,
a derandomized 100-example run that fails unless at least 30% of confirmed claims survive as confirmed, at
least 10 are excluded and 10 lowered, and every mutation kind occurs. Measured on the same 100
derandomized examples, confirmed claims generated / survived as confirmed / lowered / excluded:
before 122 / 20 (16%) / 4 / 98; after 252 / 161 (64%) / 46 / 45. Mutation counts after: none 148,
wrong_evidence 27, drop_supports 18, case_change 15, role_moved 14, unknown_id 13, missing_excerpt 9,
altered_excerpt 8. Unicode whitespace is still not generated (see the note under D2).

**D2, Minor, FIXED (tests).** Added deterministic fixture tests for step 6 (link removal, with
`model_validate` round trip), step 7 (`support_level` forced to none), the insufficient-job cap,
and the (b) rewrite. P20 now asserts that `ValidatedClaims` and code outputs round-trip through
`model_validate`. The registry in P20 is still one fixed constant and P19 still does not generate
steps 6 and 7 (not changed). Original finding: `test_idempotence_property.py:48-108` and
`test_reference_rules_property.py`. Step 6, step 7 and the insufficient-job cap are reached only
about 3 to 4 times per 100 examples in P20 (link removed 3, insufficient cap 4, CO finding lowered 3),
and not at all in P19. P20 uses one fixed registry although Property 20 says "any registry". No test
round-trips validator outputs through `model_validate`, so the `model_copy(update=...)` results
(:212, :239-247, :266-276, which skip pydantic validation) are not checked against contract
invariants. Fix: bias generators toward those branches, generate the registry, and assert
`type(c).model_validate(c.model_dump()) == c` for every output claim.

**D3, Important, FIXED. Decided by both developers: option (2).** The validator no longer raises. For
each claim kind the first occurrence in input order is validated normally. Every later occurrence is
excluded. `ValidationSummary` allows one entry per `(kind, id)`, so the excluded duplicate has no
entry. It is recorded in the new `ValidationResult.duplicates` tuple (for example
"root_cause rc-1: duplicate root_cause id, excluded (the first occurrence in input order is kept)").
No contract change. Original finding: Duplicate claim IDs raise
`EvidenceValidationError`. `SynthesisOutput` only enforces unique root-cause IDs within a job, so a valid
two-job `SynthesisOutput` with the same `root_cause_id` in both jobs (probe run, it validates) flattens
into `ValidatedClaims` and crashes validation. Finding IDs from different agents can collide the same
way. Fix: enforce investigation-wide uniqueness in the contract (G-6 change), or have the flattening
caller namespace the IDs. Otherwise let `validate` exclude the later duplicate with a recorded reason
instead of raising. Needs B's decision because it touches the summary key.

**D4, Minor, FIXED.** Link removal, forced `support_level=none`, added `no_direct_evidence` and the (b) role change are now named in the entry reason. Original finding: Mutations that are not status changes
are not visible in the summary. A root cause of status UP input with `support_level` other than `none`
is rewritten and reported as plain `kept_unverified`. A link removal is reported as `accepted`, with a note
only in `reason` (`_with_note`). Adding `no_direct_evidence` has no note. Fix: add a note for each rewrite.

**D5, Minor, FIXED (relationships).** Relationships that cite an unknown ID are dropped and reported in `location_problems` as `code_output <n>: relationship <i> cites unknown evidence ...`. `findings` and `mismatches` of code outputs remain unvalidated (see (g)). Original finding: `code_outputs` are only location-checked. Their
`relationships[].citations` are never checked for unknown IDs (FR-16.3 says every cited reference), and
the returned outputs still hold unvalidated `findings` and `mismatches`. A caller that reads
`result.code_outputs[i].findings` would get claims the validator excluded or lowered. Fix: check relationship
citation IDs and report problems, and either strip `findings` from the returned outputs or document
that only `result.claims` is authoritative.

**D6, Minor, FIXED.** The validator builds the location messages itself, with the output and location index, and no longer depends on the wording in `agents.py`. A test checks it agrees with `location_problems` on the number of invalid locations. Original finding: The location message is rewritten with
`m.replace("location 0", "location", 1)`, which depends on the wording in `agents.py:221`. The location index
within the output is lost. Fix: add a single-location check or an index argument on the contract, or number
the locations in the validator.

**D7, Minor, FIXED.** `view(evidence_ids=<str>)` raises `TypeError`. A non-retrieved key (LOG) in `tau_rel_by_source` raises `EvidenceValidationError(code="validation.invalid_threshold")`. Original finding: `view(evidence_ids="ev_abc...")` with a bare `str` iterates
characters and silently returns an empty view. `tau_rel_by_source` with a `LOG` key is silently ignored.
Fix: reject a `str` for `evidence_ids`, and reject non-retrieved keys.

Also checked and found fine: determinism (sorted IDs, no set iteration in output), no mutation of
inputs (copies via `model_copy`), no raising of status, step order, summary counts vs entries, the
threshold edge (`==` admitted), conflict handling, excerpt normalization equal to the design.

## 7. Review checklist for Developer B

- Confirm section 5 (a) to (g), especially (a), (b), (c) and (e).
- Decide D3 (ID uniqueness) and whether the validator may raise.
- Read `_assess` (validator.py:134-190) against design steps 1 to 5, then `_root_cause` and `_recommendation` for steps 6 and 7.
- Check the Code RAG threshold plumbing: who passes `tau_rel_by_source` (OD-11) and what `relevance` the producers set.
- Run `.venv/bin/python -m pytest -q -p no:cacheprovider tests/validation` and look at the P18 generator (D1).
- Check that the report generator and orchestrator use `result.claims` (not `code_outputs[*].findings`) and pass `insufficient_job_ids`.

Tasks 20.1 to 20.5 stay **in progress** until Developer B approves. Nothing here is approved.
