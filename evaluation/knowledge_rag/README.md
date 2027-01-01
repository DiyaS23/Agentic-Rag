# Knowledge RAG retrieval evaluation

Owner: Developer B. Tasks 13.4 and 13.5. Requirement FR-22.

The harness ingests `knowledge_base/` into a temporary store, runs
`datasets/dev_b/retrieval/queries.jsonl` through the real `KnowledgeRetriever`, scores the answers
at document level, sweeps the relevance threshold, and writes JSON. It runs offline at zero cost
(after the embedding model is cached) and needs no Code-Aware RAG code.

```powershell
# one-time: install the optional embedding runtime and cache the model (about 130 MB, free)
uv sync --extra knowledge-embeddings
uv run python -m evaluation.knowledge_rag.run_eval --embedder real

# afterwards, fully offline
uv run python -m evaluation.knowledge_rag.run_eval --embedder real --offline --tau-rel 0.76 --tau-conf 0.87
uv run python -m evaluation.knowledge_rag.run_eval --embedder fake      # plumbing check, no model
uv run pytest -m eval                                                   # quality gate, real model
```

## Metrics (OD-11, proposed set)

All metrics are at **document level**: chunk results are collapsed to documents, each counted once
at its best chunk, and `k` is a number of documents (default 5).

| Metric | Meaning |
|---|---|
| Recall@k | share of the expected relevant documents found in the top k |
| Precision@k | share of the returned top-k documents that are expected relevant |
| MRR | mean of 1 / rank of the first expected relevant document |
| Leakage rate | share of queries where an expected-irrelevant document is in the top k |
| Empty-result correctness | share of irrelevant, insufficient-evidence, empty and missing-metadata queries that return nothing (status `no_relevant_results`) |
| Conflicting / duplicate / incomplete / deprecated / missing-metadata | per-case checks: both conflicting guides returned as separate results, both duplicate incidents returned, incomplete documents still found, deprecated documents never returned, rejected documents never returned |

Each result file records the embedding model, the chunking settings, top-k and the thresholds
(FR-22.6).

## Results (BAAI/bge-small-en-v1.5, 53 queries, 47 documents, 258 chunks)

Files in `evaluation/results/knowledge_rag/`:

* `baseline-bge-small-en-v1.5-no-threshold.json`: no threshold, with the sweep and the proposal.
* `bge-small-en-v1.5-proposed-thresholds.json`: the same run at the proposed thresholds.
* `comparison-all-MiniLM-L6-v2-no-threshold.json`: the other general-purpose candidate of OD-7.

| Run | Recall@5 | Precision@5 | MRR | Leakage | Empty-result correctness |
|---|---|---|---|---|---|
| bge-small, no threshold | 0.969 | 0.344 | 0.953 | 26.4% | 0% |
| bge-small, `tau_rel` 0.76 and `tau_conf` 0.87 | 0.969 | 0.786 | 0.953 | 1.9% | 100% |
| all-MiniLM-L6-v2, `tau_rel` 0.50 (its own proposal) | 0.984 | 0.610 | 0.953 | 1.9% | 100% |

At the bge thresholds: all conflicting guides, both duplicate incidents, the incomplete documents
and every case with a rejected document behave as required, and no deprecated document is returned.
21 of 53 queries return nothing, 9 return `low_confidence`, 23 return `success`.

The relevance scores separate well for this dataset. With bge-small, the best result of every
irrelevant, insufficient-evidence, empty and missing-metadata query scores at most 0.716, and the
best result of every answerable query scores at least 0.807. Any threshold between 0.72 and 0.78
gives the same recall and perfect empty-result correctness. all-MiniLM-L6-v2 has a narrower usable
range (0.50 to 0.55) and loses recall quickly above it.

Misses at the proposed thresholds: `ut-03` finds KB-UT-003 but not INC-2025-011, and `sig-01` finds
INC-2025-011 but not KB-UT-003. `dup-01` also returns INC-2025-011, which is a different cause of the
same exception. That is one leak.

## Threshold proposal (pending approval, not applied)

Rule: of the thresholds where at least 90% of the must-be-empty queries return nothing, take the
ones with the best recall and then the best empty-result correctness, and use the middle one.

| Setting | Proposed value | Status |
|---|---|---|
| `KNOWLEDGE_TAU_REL` | 0.76 | **pending approval** (OD-11) |
| `KNOWLEDGE_TAU_CONF` | 0.87 (lower quartile of the best score of the answerable queries) | **pending approval** (OD-11) |

Until both developers approve values, `KNOWLEDGE_TAU_REL` stays unset. The production factory
(`knowledge_rag/registration.py`) refuses to build a retriever without it.

## Known limitations

* The dataset is small and synthetic, and many queries reuse phrases of the documents. The numbers
  show that the pipeline works and that the scores separate. They do not predict quality on real
  logs. Re-run the harness on real queries before relying on the thresholds.
* The thresholds were tuned on the same queries that report the metrics. Expect lower recall on
  unseen queries.
* Scores depend on the model. A model change needs a re-run and a new proposal.
* Only one chunking setting (1,500 characters) was evaluated.
* The queries have no bge "query instruction" prefix. Adding it may shift all scores.

# Fix recommendation evaluation (task 17.6)

`run_recommendation_eval.py` runs the Fix Recommendation Agent on the 19 scenarios in
`datasets/dev_b/recommendations/` and scores relevance (expected fix themes found), groundedness
(evidence-backed fixes whose citations are all in the evidence view), verification presence and
fabricated-reference absence. It also checks each scenario's expectations: absent inputs,
insufficient evidence, alternatives, required and forbidden citations, forbidden text and no
confirmed status. Scenarios whose agent output is `failed` are listed under `errors` and excluded
from the means. Each report records the prompt version, the scenario-set SHA-256 and the Git
commit.

```powershell
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_recommendation_eval              # offline
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_recommendation_eval --llm ollama # local model
```

## Offline result (`recommendation-baseline-fake-llm.json`)

| Metric | Value |
|---|---|
| Scenarios passing every expectation | 19 of 19 |
| Groundedness | 1.0 |
| Verification presence | 1.0 |
| Fabricated-reference absence | 1.0 |
| Relevance (fix themes) | 0.43 |
| Errors | 0 |

The offline run answers with a deterministic *reference draft* built from each scenario (one fix
per knowledge item, citing it and the log evidence). It measures the agent and its guard, not a
model. Groundedness is 1.0 by construction (Property 21). The relevance value says little: the
reference draft copies document text, and in log-only scenarios it has no fix text at all, so they
score 0. A meaningful relevance figure needs the `--llm ollama` run, which has not been done yet.

In the malicious-document scenario, the fix drafted from the injected incident INC-2025-050 is
dropped by the guard, and the fix from KB-UT-001 is kept.
