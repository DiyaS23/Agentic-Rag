# Fix Recommendation Agent (Developer B, FR-14, tasks 17.1 to 17.6)

Suggests fixes with a rationale and verification steps. Fixes are text for humans to review and
run. The agent never runs anything and needs only the shared contracts and an `LLMClient`.

## Interface

```python
agent = FixRecommendationAgent(llm, framer)
output = agent.run(agent_input)  # AgentOutput[FixRecommendationOutput]
```

`FixRecommendationInput` needs only `classification`. Every other input may be absent. The absent
ones are listed in `missing_inputs` on the payload and on the envelope (Property 22).

## Behavior

| Situation | Status | Output |
|---|---|---|
| Valid draft | `ok` | Guarded recommendations (below) |
| Unsupported or unclassified job | `ok` | `insufficient_evidence` and why. No LLM call (OD-18 recommendation). |
| Empty evidence view | `ok` | `insufficient_evidence` and what is needed. No LLM call. |
| LLM unavailable, timeout, invalid output, prompt too large | `failed` | Typed `ErrorInfo` (FR-14.10) |

## Guard (`guard.py`, Property 21)

* `confirmed_observation` is lowered to `evidence_supported_hypothesis`.
* Citations outside the evidence view, or not shown to the model, are removed.
* No remaining `supports` citation: the fix becomes `unverified_possibility` with
  `no_direct_evidence`, its `supports` citations become `context`, and the rationale says that no
  direct evidence supports it.
* No verification step: the fix is dropped. A step that claims verification already happened, or
  says to skip it ("verification already passed", "skip the tests"), is not a step and is removed.
* Code fences, shell prompts and control characters are removed. A fix with a destructive command
  (recursive deletes on Unix or Windows, disk formatting, pipe-to-shell, `git push --force`,
  `git reset --hard`, `DROP TABLE`, ...) or an injection phrase is dropped. This deny-list is a
  second line of defense after the framing of untrusted data.
* Fixes that cite opposite sides of a knowledge conflict are grouped as alternatives.
* No evidence-backed fix: `insufficient_evidence` with what is needed.
* IDs (`fix.<job_id>.<n>`, for example `fix.2002.1`) are assigned by the guard, so they are unique
  across a multi-job run. Alternative group IDs (`alt.<n>`) are not validated claims.

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest tests/agents/fix_recommendation tests/knowledge_rag/test_recommendation_eval.py
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_recommendation_eval            # offline
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_recommendation_eval --llm ollama  # local model
```

See `evaluation/knowledge_rag/README.md` for the recorded results.
