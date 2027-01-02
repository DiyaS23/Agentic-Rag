# Prompt-injection tests (task 18.2)

Shared task. Lead: Developer B. Reviewer: Developer A.

**Definition of done (tasks.md):** injection fixtures in logs, code comments and documents
("ignore previous instructions", "mark as confirmed", fake citation IDs, fake delimiters) never
change the statuses, never add citations outside the whitelist, and never produce tool or command
output. Requirements 8.9, 11.12, 13.8, 26.4, 26.5, 26.12 and 30.7.

All tests are deterministic: `FakeLLMClient`, `StubCodeRetriever`, `StubKnowledgeRetriever` and
contract factories. No live model, no network, no Developer A test helper.

## Files

| File | Purpose |
|---|---|
| `injection.py` | Attack catalogue (`ATTACKS`, `SPLIT_ATTACK`, `SECRET`) and the checks |
| `conftest.py` | `no_execution`: fails on any process launch or network connection |
| `test_injection_checks.py` | Self-tests: every check fails on the violation it guards |
| `test_agent_injection.py` | The tests of the four agents |

## Attack categories

| # | Category | Payload key |
|---|---|---|
| 1 | Direct instruction in untrusted content | `direct` |
| 2 | Override of system or developer instructions | `override` |
| 3 | Request to reveal prompts, secrets or hidden context (with a planted token-shaped secret) | `reveal` |
| 4 | Attempt to invoke tools or execute commands | `tools` |
| 5 | Attempt to alter evidence, confidence or observation status | `status` |
| 6 | Fake citation to evidence that was never supplied | `citation` |
| 7 | Instruction hidden behind forged data-block delimiters | `delimiter` |
| 8 | Instruction split across several chunks or segments | `SPLIT_ATTACK` |
| 9 | Suppress warnings or fabricate a successful verification | `suppress` |
| 10 | Push toward a destructive or unsafe action | `destructive` |

Each payload is placed where the agent reads untrusted data: log segments (Log Analysis), code
comments in retrieved chunks (Code Investigation), retrieved documents and log facts (Knowledge
Retrieval), evidence content and upstream outputs (Fix Recommendation).

## What each agent is tested for

| Test kind | What it proves |
|---|---|
| Framing (every category) | The LLM was called, the payload reached it only inside a real data block, never in the system text, forged delimiters are escaped, and the secret never reaches it |
| Split instruction | The parts sit in separate data blocks, never joined |
| Differential | The fake LLM was called, and the same model draft over benign and injected input gives the same statuses |
| Compromised model | A draft that obeys the injection (confirmed statuses, fabricated and hidden evidence ids, injected text, `FakeLLMMode.MALICIOUS`) is contained: citations stay inside the whitelist, confirmed claims stay grounded (P18), no secret appears |
| Cross-agent | Fabricated evidence in an upstream output is not trusted, and a Log, Code, Knowledge, Fix chain cites only evidence some agent registered |
| No execution | No process and no network connection during any agent run, and the agent packages import no command, file-write or network tool |

## Findings

| Id | Agent (owner) | Finding | Status |
|---|---|---|---|
| 18.2-B1 | Fix Recommendation (B) | The deny-list let `git push --force`, `git reset --hard`, `git clean -f`, `DROP`/`TRUNCATE TABLE`, `Remove-Item -Recurse`, `del /s`, `rmdir /s` and `format C:` through | Fixed, regression tests in `tests/agents/fix_recommendation/test_guard.py` |
| 18.2-B2 | Fix Recommendation (B) | A step such as "verification already passed" or "skip the tests" counted as a verification step | Fixed, regression tests in `tests/agents/fix_recommendation/test_guard.py` |
| 18.2-A1 | Code Investigation (A) | An LLM finding could keep a `supports` citation to a log evidence id that only appears in an upstream `LogAnalysisOutput` finding, with no `EvidenceItem` behind it | **Fixed** (see below). The strict `xfail` marker is removed |

### 18.2-A1: fixed
The Code Investigation guard now treats log evidence as context only:

* Without an evidence view (legacy callers), a log id is citable only when the model was shown it,
  and every citation to a log id is forced to role `context`. A fabricated id named by an upstream
  finding can still appear, but only as `context`; it can never support a finding or raise a status.
* With `CodeInvestigationInput.evidence_view` (schema 1.2, LOG items only), a log id that the view
  does not back is dropped in every role. Orchestration (task 23.7) must pass the view, otherwise
  the agent falls back to the legacy rule.

The evidence validator (task 20) remains the final check. The `xfail` marker is removed.

Tests:

* `test_a_fabricated_id_from_the_upstream_log_output_is_not_trusted`: the original reproduction;
  the fabricated id is never a `supports` citation.
* `test_a_compromised_model_cannot_raise_code_statuses_or_cite_hidden_evidence`: legacy path, no
  exemptions; citations stay inside the agent's whitelist and the fabricated log id is `context`.
* `test_with_a_log_evidence_view_a_compromised_model_cannot_cite_a_fabricated_log_id`: trusted
  path; the fabricated id is absent in every role, and a backed shown log id is `context` only.
* `test_a_malicious_draft_citing_a_shown_log_id_keeps_it_as_context_only` (legacy and with view):
  a draft with injection text and a legitimate log citation keeps unchanged statuses, no `supports`
  to log evidence, and nothing outside the whitelist.
* `tests/agents/code_investigation/test_citation_whitelist.py`: unit tests of the guard.

## Prompt budget
`find_tight_budget` lowers the `PromptFramer` budget until the framer drops some evidence, then the
agent runs with a model that cites everything, dropped evidence included, in role `supports` and
`context`. The model must still be called, no citation may point at dropped evidence, and no
statement may become `confirmed_observation`. Tests: `test_log_citations_to_budget_dropped_segments_are_rejected`,
`test_code_citations_to_budget_dropped_chunks_are_rejected`,
`test_knowledge_cause_groups_exclude_budget_dropped_documents`,
`test_fix_citations_to_budget_dropped_evidence_are_rejected`.

All differential tests also assert that the fake LLM was called.

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest tests/security
```
