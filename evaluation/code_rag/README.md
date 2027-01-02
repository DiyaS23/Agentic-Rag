# Code RAG retrieval evaluation (FR-21, tasks 10.4 and 10.5)

The harness indexes the Java dev app in `datasets/dev_a` with the real `CodeIndexer`, runs the real
`CodeRetriever` for every query in `datasets/dev_a/retrieval/queries.jsonl`, and scores the results.
It does not use any Knowledge RAG code.

## How to run

Offline plumbing check (FakeEmbedder, no model download, scores are meaningless):

```bash
python -m evaluation.code_rag.run_eval
```

Real model (needs `uv sync --locked --inexact --extra knowledge-embeddings`, which installs
`sentence-transformers==6.3.0`). The model is downloaded from Hugging Face on first use. Set
`HF_HUB_OFFLINE=1` afterwards to run from the local cache:

```bash
python -m evaluation.code_rag.run_eval --embedder real --model BAAI/bge-small-en-v1.5 \
    --k 5 --tau-rel none 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90
```

Several `--tau-rel` values run a sweep. The harness writes one report per value plus a summary
(`<timestamp>-<model>.json`) to `evaluation/results/code_rag/`. `--tau-rel none` is the
no-threshold baseline. `--tau-conf` and `--output` are optional. No threshold has a default in
code (OD-11).

## What is measured

Per query, at cutoff `k` (here 5): Recall@k, Precision@k and MRR over positive queries (kinds
`relevant` and `duplicate_symbol`, 45 queries). For negative queries (`irrelevant` 17 and
`insufficient_evidence` 5, 22 in total) the false-positive rate is the share of queries for which
at least one chunk is returned at `tau_rel`. A returned location counts as a hit when its path and
line range overlap an expected location. Queries run against the base app or the app after the
scenario patch (16 scenario variants). Errored queries are excluded from means and listed in the
report (none in these runs).

## Dataset and run identity

| Item | Value |
| --- | --- |
| Queries | 67 (45 positive, 22 negative) |
| `queries.jsonl` SHA-256 | `c9609db39345a5c739543c37a379027b6ea82f984bd27ed17bdebd7191bccc29` |
| Indexed source tree SHA-256 (all variants) | `fb299e535369e9fb96df91dbf0a4f31dd1a51a04704999fbc8da51ef12b28712` |
| Base app tree SHA-256 | `c9f9e85d2748e511d0fb02b9f127165f191f8c2bfd62f40b2ba84f2c16d56754` |
| Chunking | max 80 lines, 4000 chars, 5 lines window overlap |
| Index version | `cidx-1` |
| `git_commit` field in the run reports | `43e284c6d74027f081c44fccd9adbafa49978e10`. **It does not identify the code that ran.** The harness, metrics and index code were uncommitted when the runs were made, so no commit reproduces them. Identity rests on the input hashes in this table and in `run_metadata`. |
| Packages | sentence-transformers 6.3.0, torch 2.16.0, transformers 5.27.1 (from `uv.lock`) |

Per-variant tree hashes are in the `run_metadata` of the summary files.

## Results

Files in `evaluation/results/code_rag/`:

| File | Content |
| --- | --- |
| `20261231T101232Z-BAAI_bge-small-en-v1.5.json` | Sweep summary, 14 values (`none`, 0.30 to 0.90 step 0.05) |
| `20261231T101232Z-BAAI_bge-small-en-v1.5-taunone.json` | Full report, no threshold |
| `20261231T101232Z-BAAI_bge-small-en-v1.5-tau0.7.json` | Full report at the proposed threshold |
| `20261231T101334Z-sentence-transformers_all-MiniLM-L6-v2.json` | Sweep summary, same 14 values |
| `20261231T101334Z-sentence-transformers_all-MiniLM-L6-v2-taunone.json` | Full report, no threshold |
| `20261231T101334Z-sentence-transformers_all-MiniLM-L6-v2-tau0.37.json` | Full report at the proposed threshold (separate run) |
| `threshold-analysis-bge-small-en-v1.5.json` | Offline analysis of the bge `taunone` report (see below) |
| `threshold-analysis-all-MiniLM-L6-v2.json` | Offline analysis of the MiniLM `taunone` report |

The summaries list a `report_file` for every sweep value. Only the files above were kept. The other
per-threshold reports (about 110 KB each) can be regenerated with the command above. A re-run of
`bge-small-en-v1.5` at 0.70 with `HF_HUB_OFFLINE=1` gave identical aggregates.

### Offline threshold analysis (recorded)

`evaluation/code_rag/threshold_analysis.py` reads a `taunone` report and recomputes everything
for any threshold without embedding again. This is exact: the harness sends `top_k = k` and
`min_relevance = tau_rel`, and the retriever filters first and cuts at `top_k` last, so the
`relevance >= tau_rel` subset of the recorded top 5 is the result of a run at that `tau_rel`. The
metric code is `metrics.py` itself. Checks against the recorded runs:

- The recomputed aggregates at 0.70 (bge) and 0.37 (MiniLM) equal the recorded `tau0.7` and
  `tau0.37` reports (largest difference 0.0). `--verify` does this check and stores it.
- The 13 sweep values per model in the two summary files (0.30 to 0.90 step 0.05) match the
  analysis to within 5e-7 (rounding) on Recall@5, Precision@5, MRR and all three false-positive
  rates.

```bash
python -m evaluation.code_rag.threshold_analysis \
    --report evaluation/results/code_rag/20261231T101232Z-BAAI_bge-small-en-v1.5-taunone.json \
    --verify evaluation/results/code_rag/20261231T101232Z-BAAI_bge-small-en-v1.5-tau0.7.json
```

Each output file records the SHA-256 of the input report, of the queries file (which must equal the
hash in the report), of `threshold_analysis.py` and `metrics.py`, the git HEAD with a flag for
uncommitted changes in `evaluation` and `src`, and the full tables: `tau_rel` from 0.30 to 0.90 in
steps of 0.01 (quality, false positives by kind, margin to the highest negative), `tau_conf` from
0.30 to 0.90 in steps of 0.01 (top-1 precision with a 95% Wilson interval, confident share),
leave-one-out over the negatives and 5-fold cross-validation. Every row in the tables below comes
from these two files. Nothing is chosen or applied by the analysis.

Runtime on a laptop CPU, including index builds for 17 source variants: bge-small 62 s for 14
thresholds, MiniLM 32 s. The dependency install took 16 s.

### BAAI/bge-small-en-v1.5 (384 dimensions)

| tau_rel | Recall@5 | Precision@5 | MRR | FP rate, irrelevant (17) | FP rate, insufficient (5) | FP rate, all (22) | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 0.948 | 0.249 | 0.873 | 1.000 | 1.000 | 1.000 | |
| 0.30 to 0.52 | 0.948 | 0.249 | 0.873 | 1.000 | 1.000 | 1.000 | -0.399 to -0.179 |
| 0.55 | 0.948 | 0.253 | 0.873 | 0.941 | 0.800 | 0.909 | -0.149 |
| 0.60 | 0.926 | 0.250 | 0.851 | 0.882 | 0.400 | 0.773 | -0.099 |
| 0.65 | 0.915 | 0.307 | 0.851 | 0.471 | 0.000 | 0.364 | -0.049 |
| 0.66 | 0.904 | 0.338 | 0.851 | 0.294 | 0.000 | 0.227 | -0.039 |
| 0.67 | 0.859 | 0.338 | 0.802 | 0.294 | 0.000 | 0.227 | -0.029 |
| 0.68 | 0.837 | 0.405 | 0.796 | 0.118 | 0.000 | 0.091 | -0.019 |
| 0.69 | 0.837 | 0.429 | 0.796 | 0.118 | 0.000 | 0.091 | -0.009 |
| **0.70** | 0.770 | 0.403 | 0.752 | 0.000 | 0.000 | 0.000 | +0.001 |
| 0.71 | 0.715 | 0.383 | 0.685 | 0.000 | 0.000 | 0.000 | +0.011 |
| 0.72 | 0.670 | 0.394 | 0.641 | 0.000 | 0.000 | 0.000 | +0.021 |
| 0.75 | 0.526 | 0.380 | 0.507 | 0.000 | 0.000 | 0.000 | +0.051 |
| 0.80 | 0.200 | 0.167 | 0.189 | 0.000 | 0.000 | 0.000 | +0.101 |
| 0.85 | 0.044 | 0.044 | 0.044 | 0.000 | 0.000 | 0.000 | +0.151 |
| 0.90 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | +0.201 |

Margin is `tau_rel` minus the highest negative top-1 relevance (0.698885). The step-0.05 rows are
in the sweep summary. The rows at 0.66, 0.67, 0.68, 0.69, 0.71 and 0.72 are only in
`threshold-analysis-bge-small-en-v1.5.json`. The false positives at 0.68 and 0.69 are the same two
irrelevant queries: `q_irr_005` (0.6989) and `q_irr_002` (0.6939). At 0.66 and 0.67 three more leak:
`q_irr_014` (0.6763), `q_irr_010` (0.6722) and `q_irr_004` (0.6707).

Top-1 relevance of negative queries: min 0.526, median 0.625, max 0.699. Top-1 relevance of
positive queries: min 0.598, median 0.765, max 0.865. The top-1 chunk of a positive query matches an
expected location for 37 of 45 queries.

### sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)

| tau_rel | Recall@5 | Precision@5 | MRR | FP rate, irrelevant (17) | FP rate, insufficient (5) | FP rate, all (22) | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 0.881 | 0.236 | 0.750 | 1.000 | 1.000 | 1.000 | |
| 0.30 | 0.826 | 0.293 | 0.717 | 0.353 | 0.200 | 0.318 | -0.068 |
| 0.35 | 0.793 | 0.320 | 0.687 | 0.118 | 0.000 | 0.091 | -0.018 |
| 0.36 | 0.793 | 0.360 | 0.687 | 0.118 | 0.000 | 0.091 | -0.008 |
| **0.37** | 0.774 | 0.366 | 0.687 | 0.000 | 0.000 | 0.000 | +0.002 |
| 0.38 | 0.774 | 0.394 | 0.687 | 0.000 | 0.000 | 0.000 | +0.012 |
| 0.39 | 0.763 | 0.407 | 0.687 | 0.000 | 0.000 | 0.000 | +0.022 |
| 0.40 | 0.711 | 0.384 | 0.653 | 0.000 | 0.000 | 0.000 | +0.032 |
| 0.45 | 0.633 | 0.363 | 0.564 | 0.000 | 0.000 | 0.000 | +0.082 |
| 0.50 | 0.522 | 0.337 | 0.482 | 0.000 | 0.000 | 0.000 | +0.132 |
| 0.60 | 0.189 | 0.157 | 0.200 | 0.000 | 0.000 | 0.000 | +0.232 |
| 0.70 | 0.022 | 0.022 | 0.022 | 0.000 | 0.000 | 0.000 | +0.332 |
| 0.75 to 0.90 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | +0.382 to +0.532 |

The rows at 0.36, 0.37, 0.38 and 0.39 are only in `threshold-analysis-all-MiniLM-L6-v2.json`. The
two highest negatives are `q_irr_016` (0.368281) and `q_irr_005` (0.367981), 0.0003 apart.

Top-1 relevance of negative queries: min 0.130, median 0.227, max 0.368. Top-1 relevance of
positive queries: min 0.252, median 0.523, max 0.713. The top-1 chunk of a positive query matches an
expected location for 30 of 45 queries.

Precision@5 is low for every setting because most queries have one or two expected locations and
k is 5. Compare precision between rows, not against 1.0.

## Threshold proposal

**Pending approval by both developers (OD-11). Not set in `Settings`, `.env.example` or
`docs/decisions.md`.** The values come only from the Code RAG results above, not from the Knowledge
RAG thresholds. The full recommendation with alternatives, risks and the missing validation is in
`docs/reviews/od-11-code-thresholds.md`.

| Model | `tau_rel` | `tau_conf` |
| --- | --- | --- |
| `BAAI/bge-small-en-v1.5` (OD-7 provisional model) | 0.71 | 0.76 |
| `sentence-transformers/all-MiniLM-L6-v2` (comparison) | 0.37 | 0.55 |

An earlier version of this file proposed 0.70 for bge-small. The recorded analysis shows why 0.71 is
preferred (below).

Justification for `tau_rel`:

- A zero-false-positive `tau_rel` must be above the highest negative top-1 relevance. For bge-small
  that is 0.698885, so 0.70 is the lowest grid value that works, with a margin of only +0.0011. For
  MiniLM the highest is 0.368281, so 0.37 works with a margin of +0.0017.
- `tau_rel` was chosen on the same 22 negatives it is scored on. Holding out each negative in turn
  and re-deriving the threshold from the other 21 shows how much this matters. The grid value stays
  0.70 every time, because the two highest negatives (0.6989 and 0.6939) both fall between 0.69 and
  0.70. Taken exactly instead of on the grid, holding out `q_irr_005` leaves a threshold of 0.6939 and
  `q_irr_005` exceeds it by 0.0050. Five-fold cross-validation agrees: no leak on the grid, one
  leak when the threshold is taken exactly (the fold holding out `q_irr_005`).
- The margin of 0.70 (+0.0011) is smaller than that leak (0.0050), so 0.70 is treated as fragile.
  0.71 has a margin of +0.0111, larger than the 0.0050 leak, and still zero false positives (Recall@5 0.715, Precision@5 0.383,
  MRR 0.685). The cost against 0.70 is 0.055 Recall@5 and 0.067 MRR. The margin rule is a judgment
  based on the recorded numbers. It is not a statistical guarantee. With 0 of 22 negatives leaking,
  the 95% upper bound of the true false-positive rate is 12.7%.
- Alternatives for bge-small: 0.70 (Recall@5 0.770, MRR 0.752, margin +0.0011) and 0.68 or 0.69
  (Recall@5 0.837, Precision@5 0.405 or 0.429, but 2 of 17 irrelevant negatives leak, FP rate 0.118).
- For MiniLM, 0.38 has the same Recall@5 (0.774) and MRR (0.687) as 0.37, a higher Precision@5
  (0.394 against 0.366) and a margin of +0.0117. A MiniLM value is only a comparison point.

Justification for `tau_conf` (must be at least `tau_rel`; the retriever raises it to `tau_rel`
otherwise). Precision is top-1 precision: the share of queries at or above `tau_conf` whose top-1
chunk matches an expected location. Values come from the `tau_conf_table` of each analysis file:

| bge-small `tau_conf` | Queries at or above | Top-1 correct | Top-1 precision (95% interval) | Positive queries confident |
| --- | --- | --- | --- | --- |
| 0.70 | 40 | 32 | 0.800 (0.652 to 0.895) | 0.889 |
| 0.72 | 33 | 27 | 0.818 (0.656 to 0.914) | 0.733 |
| 0.74 | 30 | 25 | 0.833 (0.664 to 0.927) | 0.667 |
| **0.76** | 24 | 21 | 0.875 (0.690 to 0.957) | 0.533 |
| 0.78 | 15 | 13 | 0.867 (0.621 to 0.963) | 0.333 |
| 0.80 | 9 | 8 | 0.889 (0.565 to 0.980) | 0.200 |
| 0.82 | 6 | 5 | 0.833 (0.436 to 0.970) | 0.133 |

- 0.76 is the lowest value at which top-1 precision reaches 0.875. Higher values do not improve it
  (0.867, 0.889, 0.833) while the share of confident positive queries falls from 53% to 13–33%.
- The differences in precision are within the intervals: 21 of 24 against 25 of 30 is one query.
  The data do not separate 0.72 to 0.80. The value trades the confident share against precision.
  No negative query reaches 0.70, so all of these counts come from positive queries.
- For MiniLM top-1 precision is 0.700 at 0.38 (28 of 40), 0.714 at 0.50, 0.773 at 0.54, 0.789 at
  0.55 (15 of 19, 42% of positive queries confident) and 0.824 at 0.56. The curve is flat within the
  intervals from 0.52 to 0.60 (0.77 to 0.87), so 0.55 is a comparison value.

## Model comparison for OD-7 (still provisional)

With no negative query returning a chunk, the comparison depends on the margin:

| Setting | Recall@5 | Precision@5 | MRR | Margin |
| --- | --- | --- | --- | --- |
| bge-small at 0.70 | 0.770 | 0.403 | 0.752 | +0.001 |
| MiniLM at 0.37 | 0.774 | 0.366 | 0.687 | +0.002 |
| bge-small at 0.71 | 0.715 | 0.383 | 0.685 | +0.011 |
| MiniLM at 0.38 | 0.774 | 0.394 | 0.687 | +0.012 |

At the knife-edge thresholds bge-small has the better MRR and Precision@5. With a margin of about
0.01 the two models are level on MRR, and MiniLM has higher Recall@5 (0.774 against 0.715). bge-small
ranks the right chunk first more often (37 of 45 positive queries against 30 of 45), and without a
threshold it is clearly better (Recall@5 0.948 against 0.881, MRR 0.873 against 0.750). The
relevance scores of bge-small are compressed into a narrow band (negatives 0.53 to 0.70, positives
0.60 to 0.86), so its thresholds are more sensitive than MiniLM's (negatives 0.13 to 0.37, positives
0.25 to 0.71). Both models have 384 dimensions and need no `trust_remote_code`. The data keep
`BAAI/bge-small-en-v1.5` as a reasonable provisional choice on ranking quality, but they do not show
a clear win once thresholds need a safety margin. OD-7 stays open.

## Limitations

- The dataset is small (67 queries) and synthetic, built from one Java application and 16 scenario
  patches. Differences of a few points are within noise. One query moves recall by about 1 to 2
  points.
- Negative queries are only 22 and the top five of them lie within 0.03 of each other (bge-small
  0.671 to 0.699), so a further negative query could score above 0.70.
- The thresholds were chosen and measured on the same data, so the numbers are optimistic.
  Leave-one-out and 5-fold checks are in the analysis files, but they reuse the same 22 negatives
  and cannot replace held-out queries.
- The cross-validation folds are not grouped by scenario or topic.
- Only Java, one chunker setting (80 lines) and `k` = 5 were tested.
- Results depend on the exact model revision downloaded from Hugging Face. The revision is not
  pinned in the report.
- The `dataset.path` field of a harness report holds the path as passed on the command line, which
  is absolute by default. The committed reports were rewritten to the relative path
  `datasets/dev_a/retrieval/queries.jsonl`.
