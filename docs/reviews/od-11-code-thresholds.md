# OD-11: Code RAG thresholds (recommendation for joint review)

**Pending joint approval (OD-11). Not applied.** Nothing here is set in `Settings`, `.env.example`
or `docs/decisions.md`. Both developers must approve before any value is written.

Author: Developer A. Scope: `tau_rel` and `tau_conf` for the Code RAG, and the embedding model
(OD-7, provisional). Branch `feature/dev-a-pipeline-intelligence`, HEAD 71166ea, with uncommitted
work.

## Evidence and how to reproduce it

| Item | Value |
| --- | --- |
| Queries | `datasets/dev_a/retrieval/queries.jsonl`, 67 queries (45 positive, 22 negative: 17 irrelevant, 5 insufficient evidence), SHA-256 `c9609db3…bccc29` |
| Recorded runs | `evaluation/results/code_rag/20261231T101232Z-BAAI_bge-small-en-v1.5-taunone.json`, `20261231T101334Z-sentence-transformers_all-MiniLM-L6-v2-taunone.json` |
| Analysis | `evaluation/results/code_rag/threshold-analysis-bge-small-en-v1.5.json`, `threshold-analysis-all-MiniLM-L6-v2.json` (from `python -m evaluation.code_rag.threshold_analysis --report <taunone.json>`) |
| Exactness check | The analysis reproduces the recorded runs at 0.70 (bge) and 0.37 (MiniLM) with a maximum difference of 0.0, and the 13 sweep values per model to within 5e-7 |
| Run provenance | The reports record `git_commit` 43e284c, but the code that ran was uncommitted. That commit does not reproduce it. Each analysis file records SHA-256 hashes of its inputs and of the analysis and metric code |

All figures below are Recall@5, Precision@5 and MRR over the 45 positive queries, false positives
over the 22 negatives, and are read from the analysis files.

## Recommendation

**Model (OD-7, provisional): `BAAI/bge-small-en-v1.5`.** It ranks the right chunk first for 37 of
45 positive queries (MiniLM: 30 of 45) and is clearly better without a threshold (Recall@5 0.948
against 0.881, MRR 0.873 against 0.750). The data do not show a clear win once thresholds have a
safety margin (see "Model comparison"). OD-7 should stay open until held-out queries exist.

**`tau_rel` = 0.71** (bge-small).

| `tau_rel` | Recall@5 | Precision@5 | MRR | FP, all 22 | Margin to highest negative |
| --- | --- | --- | --- | --- | --- |
| **0.71** | 0.715 | 0.383 | 0.685 | 0 (0.000) | +0.0111 |
| 0.70 | 0.770 | 0.403 | 0.752 | 0 (0.000) | +0.0011 |

**`tau_conf` = 0.76** (bge-small). Top-1 precision 0.875 (21 of 24 queries at or above 0.76, 95%
Wilson interval 0.690 to 0.957). 53% of positive queries (24 of 45) would be confident.

Why 0.71 and not 0.70:

- The highest negative top-1 relevance is 0.698885 (`q_irr_005`). At 0.70 the margin is +0.0011.
- Leave-one-out over the 22 negatives. Each negative is held out and the threshold is re-derived
  from the other 21. On the 0.01 grid the result is 0.70 every time and no held-out negative leaks,
  because the two highest negatives (0.6989, 0.6939) sit in the same grid step. Taken exactly, the
  threshold without `q_irr_005` is 0.6939 and `q_irr_005` exceeds it by **0.0050**. That is the only
  leak, 1 of 22.
- Five-fold cross-validation (folds by sorted query ID, negatives and positives split separately)
  gives the same picture: 0 of 22 held-out leaks on the grid, 1 of 22 exactly (the fold without
  `q_irr_005`). Held-out Recall@5 per fold ranges from 0.519 to 0.889, which shows how noisy recall
  is with 9 positives per fold. Pooled, it equals the full-data value.
- 0.71 is the lowest grid value with zero false positives and a margin above that 0.0050 leak. This
  rule is a judgment built on recorded numbers. It is not a statistical guarantee.
- Cost of 0.71 against 0.70: Recall@5 −0.055 (about 2.5 positive queries' worth), MRR −0.067,
  Precision@5 −0.020.

Why 0.76 for `tau_conf` (`tau_conf` table of the bge analysis file, positive queries only, because
no negative reaches 0.70):

| `tau_conf` | Queries at or above | Top-1 correct | Top-1 precision (95% interval) | Positive queries confident |
| --- | --- | --- | --- | --- |
| 0.70 | 40 | 32 | 0.800 (0.652 to 0.895) | 0.889 |
| 0.72 | 33 | 27 | 0.818 (0.656 to 0.914) | 0.733 |
| 0.74 | 30 | 25 | 0.833 (0.664 to 0.927) | 0.667 |
| **0.76** | 24 | 21 | 0.875 (0.690 to 0.957) | 0.533 |
| 0.78 | 15 | 13 | 0.867 (0.621 to 0.963) | 0.333 |
| 0.80 | 9 | 8 | 0.889 (0.565 to 0.980) | 0.200 |

- 0.76 is the lowest value where top-1 precision reaches 0.875. Higher values do not improve it
  (0.867, 0.889, 0.833 at 0.82) while the confident share drops.
- This is weak evidence. The intervals overlap fully, and 0.72 to 0.80 differ by one or two
  queries. 0.76 is a trade of confident share against precision, not a measured optimum.

## Alternatives and trade-offs

| Option | Recall@5 | Precision@5 | MRR | FP (irrelevant / insufficient) | Margin | Comment |
| --- | --- | --- | --- | --- | --- | --- |
| bge 0.70 (earlier proposal) | 0.770 | 0.403 | 0.752 | 0 / 0 | +0.0011 | Best recall with zero false positives, and a leak of 0.005 in leave-one-out |
| bge 0.71 (recommended) | 0.715 | 0.383 | 0.685 | 0 / 0 | +0.0111 | Margin larger than the observed leak |
| bge 0.72 | 0.670 | 0.394 | 0.641 | 0 / 0 | +0.0211 | Larger margin, recall falls another 0.045 |
| bge 0.69 | 0.837 | 0.429 | 0.796 | 2 of 17 / 0 | −0.0089 | Allows `q_irr_005` (0.6989) and `q_irr_002` (0.6939) |
| bge 0.66 | 0.904 | 0.338 | 0.851 | 5 of 17 / 0 | −0.0389 | For agents that tolerate irrelevant chunks |
| MiniLM 0.38 | 0.774 | 0.394 | 0.687 | 0 / 0 | +0.0117 | Comparison only |
| MiniLM 0.37 | 0.774 | 0.366 | 0.687 | 0 / 0 | +0.0017 | Exact leave-one-out leak of 0.0003 |

`tau_conf` alternatives for bge-small: 0.74 (top-1 precision 0.833, 67% of positives confident) for
fewer low-confidence answers, or 0.80 (0.889, 20% confident) for a strict "confident" label.
MiniLM `tau_conf` 0.55 (0.789, 15 of 19, 42% confident) has no better support than 0.52 to 0.60,
where precision ranges from 0.77 to 0.87.

The false-positive trade depends on how the agents use a low-relevance chunk. If they can ignore a
weak result, 0.66 to 0.69 gives much higher recall. If a weak chunk pushes the agent to a wrong
claim, 0.71 or 0.72 is safer. That is a product decision for joint review.

## Model comparison (OD-7)

| Setting | Recall@5 | Precision@5 | MRR | Margin |
| --- | --- | --- | --- | --- |
| bge-small at 0.70 | 0.770 | 0.403 | 0.752 | +0.001 |
| MiniLM at 0.37 | 0.774 | 0.366 | 0.687 | +0.002 |
| bge-small at 0.71 | 0.715 | 0.383 | 0.685 | +0.011 |
| MiniLM at 0.38 | 0.774 | 0.394 | 0.687 | +0.012 |

bge-small leads only at the knife-edge thresholds. With a margin of about 0.01, MiniLM has the
higher Recall@5 and Precision@5 and the same MRR. bge-small keeps its advantage in ranking and
without a threshold. Its scores are compressed (negatives 0.53 to 0.70, positives 0.60 to 0.86),
so its thresholds are more sensitive.

## Risks

- **22 negatives.** The top five negatives lie within 0.03 (0.671 to 0.699). A new negative query
  could exceed 0.71. With 0 of 22 observed leaks, the 95% upper bound of the true false-positive rate
  is 12.7% (`1 - 0.05^(1/22)`).
- **Synthetic data, one application.** The queries were written for one Java app and 16 scenario
  patches, and the corpus is small. Real pipeline queries and real repositories may score
  differently.
- **Overfit.** Both thresholds were chosen on the same queries they are measured on. Leave-one-out
  and cross-validation reuse those 22 negatives and 45 positives, so they estimate stability, not
  generalization. The 0.71 margin rule was set after seeing the leak.
- **`tau_conf` is weakly supported** (intervals overlap across 0.72 to 0.80).
- **Model revision not pinned.** Scores depend on the Hugging Face revision that was downloaded. A
  different revision can shift scores, and the margin is only 0.011.
- **Provenance.** The run reports name a commit that does not contain the code that ran. Reproduce
  from the input hashes. Re-running the harness on committed code would replace this caveat.
- **Scope.** Java only, one chunking setting (80 lines, 5 lines overlap), `k` = 5.

## Needed before final approval

1. A held-out set of code queries written independently of these 67 and of the thresholds, as
   Developer B did for the Knowledge RAG. Aim for at least 60 negatives (zero leaks would then bound
   the false-positive rate at about 5%) and 60 positives, with real-looking pipeline queries,
   and include some from another repository.
2. Re-run `threshold_analysis` on a new `taunone` report for that set, with the harness and metric
   code committed first, so the report's commit identifies the code.
3. Pin the embedding model revision in the run configuration and report.
4. Joint decision on the false-positive versus recall trade, and on OD-7 given the comparison above.
5. Only then write the values to `Settings`, `.env.example` and `docs/decisions.md`.
