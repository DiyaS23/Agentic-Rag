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

## Held-out threshold revalidation (BAAI/bge-small-en-v1.5)

The proposal above (τ_rel 0.76, τ_conf 0.87) was chosen on the same 53 queries that report it.
`datasets/dev_b/retrieval/heldout_queries.jsonl` holds 29 new queries written without looking at
any score:

* 18 answerable queries, 3 or 4 per category, in CI log wording with new identifiers.
* 7 in-domain failures that the corpus does not cover: ESLint, npm `ERESOLVE`, job timeout,
  SonarQube gate, Helm lock, Go module proxy and license check.
* 4 out-of-domain queries.

A dataset test checks that no held-out query copies a tuning query (word overlap below 0.6).

```powershell
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_eval --embedder real --offline --queries datasets/dev_b/retrieval/heldout_queries.jsonl --tau-rel 0.76 --tau-conf 0.87 --out evaluation/results/knowledge_rag/heldout-bge-small-en-v1.5-proposed-thresholds.json
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_eval --embedder real --offline --queries datasets/dev_b/retrieval/heldout_queries.jsonl --out evaluation/results/knowledge_rag/heldout-bge-small-en-v1.5-no-threshold.json
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.threshold_analysis --offline --queries datasets/dev_b/retrieval/heldout_queries.jsonl --queries datasets/dev_b/retrieval/queries.jsonl --out evaluation/results/knowledge_rag/threshold-revalidation-bge-small-en-v1.5.json
```

### Measured

At the proposed thresholds:

| Metric | Tuning set (53) | Held-out (29) |
|---|---|---|
| Recall@5 | 0.969 | 0.833 |
| Precision@5 | 0.786 | 0.532 |
| MRR | 0.953 | 0.778 |
| Leakage of expected-irrelevant documents | 1.9% | 0% |
| Must-be-empty queries returning nothing | 100% (20/20) | 100% (11/11) |

Score separation:

| | Tuning set | Held-out |
|---|---|---|
| Highest score of a must-be-empty query | 0.716 | **0.749** (license check) |
| Lowest best score of an expected document | 0.807 | **0.690** (order-dependent test, described in prose) |
| One τ_rel separates the groups | yes | **no** |

Fixed candidate pairs on the held-out set (`threshold_analysis`; FN and FP count queries):

| τ_rel | τ_conf | False negatives (of 18) | False positives (of 11) | Low confidence |
|---|---|---|---|---|
| 0.70 | 0.80 | 1 | 4 | 4 |
| 0.72 | 0.80 | 1 | 4 | 4 |
| 0.74 | 0.82 | 2 | 2 | 4 |
| **0.76** | 0.82 | 3 | 0 | 4 |
| **0.76** | **0.87** | 3 | 0 | 14 |
| 0.78 | 0.87 | 4 | 0 | 13 |
| 0.80 | 0.87 | 5 | 0 | 12 |

* False negatives at 0.76: `h-ut-04` (best 0.690), `h-md-02` (0.735, slf4j `NoClassDefFoundError`)
  and `h-ut-02` (0.757, enum assertion). For `h-ut-02` the related incident INC-2025-012 is still
  returned.
* The in-domain negatives that score highest are near misses: license check 0.749, Helm lock
  0.744, Go proxy 0.736, job timeout 0.721. Out-of-domain queries stay at or below 0.677.
* τ_conf 0.87 marks 14 of the 16 held-out queries that return results as low confidence, including
  correct top hits (9 of 32 on the tuning set).

### Recommendations (not applied, need joint approval under OD-11)

* Keep τ_rel 0.76 as provisional. On the held-out set it kept every negative empty, at the cost of
  3 of 18 answerable queries. No τ_rel separates the two groups, so a lower value trades false
  negatives for false positives.
* Consider τ_conf near 0.82 instead of 0.87. 0.87 labels almost every correct answer
  "low confidence", which makes the warning meaningless downstream.
* The held-out queries have now been seen. Any new threshold needs another fresh query set.
* The near-miss negatives score close to τ_rel. More documents for uncovered CI failures, or the
  bge query-instruction prefix, should be evaluated before the thresholds are final.

## Real-LLM recommendation evaluation (not run)

No real model was available on 2027-01-01. The only approved provider is local Ollama (no hosted
APIs). Ollama is not installed on this machine, `http://localhost:11434` refuses connections, and
every call fails with `llm.unavailable`. A run with `--llm ollama` scores only the two scenarios
that never call the model and reports the other 17 as errors. It does not fall back to the fake
model. No result file was written for it.

To run it:

```powershell
# one time: install Ollama from https://ollama.com (free, local), then
ollama pull qwen2.5:3b
# run (settings: OLLAMA_BASE_URL, OLLAMA_MODEL, LLM_TIMEOUT_S, LLM_MAX_RETRIES)
.\.venv\Scripts\python.exe -m evaluation.knowledge_rag.run_recommendation_eval --llm ollama
```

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
