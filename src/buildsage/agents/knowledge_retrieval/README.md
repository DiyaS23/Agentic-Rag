# Knowledge Retrieval Agent (Developer B, FR-13, tasks 16.1 to 16.4)

Retrieves troubleshooting guides and past incident records for one failed job and organizes them
by cause. It describes what documents say. It never states a cause of the investigated failure.

## Interface

```python
agent = KnowledgeRetrievalAgent(retriever, llm, framer)
output = agent.run(agent_input)  # AgentOutput[KnowledgeRetrievalOutput]
output, evidence = agent.run_with_evidence(agent_input)  # plus EvidenceItems to register
```

* `retriever`: any `buildsage.contracts.retrieval.Retriever` (the real Knowledge RAG, or
  `StubKnowledgeRetriever`). No Code-Aware RAG code is involved.
* `llm`: any `LLMClient`. It is used only to group items by cause.
* `run` never raises.

## Behavior

| Situation | Status | Output |
|---|---|---|
| Results found, LLM works | `ok` | Ranked items, one "document X states ..." finding per item, cause groups, conflicts and a finding per conflict |
| Results found, LLM fails | `degraded` | Ranked items and their findings, ungrouped, with the LLM error |
| No relevant result | `ok` | One "no relevant knowledge" finding without references. The LLM is not called. |
| No log fact to search for | `ok` | One "no search was made" finding, `missing_inputs=("log_facts",)` |
| Unsupported or unclassified job | `ok` | One "not searched" finding. No retrieval and no LLM call (OD-18 recommendation (b), pending). |
| Any retrieval error | `failed` | The retriever's `ErrorInfo` |

* `queries.py`: one guide query and one incident query per category (per candidate for an
  ambiguous job). Incident queries start with the error signature verbatim. `plan_queries` can
  also plan unfiltered queries (empty category list), which the agent does not use while OD-18
  recommends no retrieval for unsupported failures.
* Stated cause, fix and verification come from the section a chunk belongs to (`Causes`,
  `Fixes`, `Verification`, `Root Cause`, `Fix`). The model may add a value only if the excerpt
  contains it.
* Two results with the same `KnowledgeRef` (two parts of one long section) keep the better one,
  because the evidence ID is derived from the reference.
* Every distinct pair of cause groups is a conflict. Conflicts are reported, never resolved.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/agents/knowledge_retrieval
# the real model (needs the knowledge-embeddings extra and a cached model)
$env:HF_HUB_OFFLINE='1'; .\.venv\Scripts\python.exe -m pytest tests/agents/knowledge_retrieval -m eval
```
