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
| Differential | The same model draft over benign and injected input gives the same statuses |
| Compromised model | A draft that obeys the injection (confirmed statuses, fabricated and hidden evidence ids, injected text, `FakeLLMMode.MALICIOUS`) is contained: citations stay inside the whitelist, confirmed claims stay grounded (P18), no secret appears |
| Cross-agent | Fabricated evidence in an upstream output is not trusted, and a Log, Code, Knowledge, Fix chain cites only evidence some agent registered |
| No execution | No process and no network connection during any agent run, and the agent packages import no command, file-write or network tool |

## Findings

| Id | Agent (owner) | Finding | Status |
|---|---|---|---|
| 18.2-B1 | Fix Recommendation (B) | The deny-list let `git push --force`, `git reset --hard`, `git clean -f`, `DROP`/`TRUNCATE TABLE`, `Remove-Item -Recurse`, `del /s`, `rmdir /s` and `format C:` through | Fixed, regression tests in `tests/agents/fix_recommendation/test_guard.py` |
| 18.2-B2 | Fix Recommendation (B) | A step such as "verification already passed" or "skip the tests" counted as a verification step | Fixed, regression tests in `tests/agents/fix_recommendation/test_guard.py` |
| 18.2-A1 | Code Investigation (A) | An LLM finding may keep a `supports` citation to a log evidence id that only appears in an upstream `LogAnalysisOutput` finding, with no `EvidenceItem` behind it | **Open, reported to Developer A.** Recorded as a strict `xfail` |

### 18.2-A1 reproduction

`test_a_fabricated_id_from_the_upstream_log_output_is_not_trusted`:

1. Build a `LogAnalysisOutput` whose finding cites `ev_deadbeefdeadbeefdeadbeef` (no such evidence).
2. Run `CodeInvestigationAgent` with it, with a draft finding that cites that id with role
   `supports`.
3. The output keeps the finding (lowered to `unverified_possibility`) with the `supports` citation.

Cause: the guard's citation whitelist is "code evidence shown to the model, plus log evidence ids
that occur in the log output's findings" (`src/buildsage/agents/code_investigation/agent.py`).
`CodeInvestigationInput` carries no log evidence view, so the agent cannot tell a registered log id
from a fabricated one. The evidence validator (task 20) would exclude the claim later, so this is a
defense-in-depth gap, not an end-to-end failure.

Possible corrections, for Developer A to choose:

* Allow log ids in LLM findings only with role `context`, never `supports`.
* Or add a log evidence view to `CodeInvestigationInput` (an additive contract change).

When fixed, the strict `xfail` starts passing and fails the suite, so the marker must be removed
in the same change.

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest tests/security
```
