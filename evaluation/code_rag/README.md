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
| Git commit at run time | `43e284c6d74027f081c44fccd9adbafa49978e10` (working tree had uncommitted changes) |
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

The summaries list a `report_file` for every sweep value. Only the files above were kept. The other
per-threshold reports (about 110 KB each) can be regenerated with the command above. Values marked
"fine" in the tables come from an extra run with finer steps whose output was not kept. A re-run of
`bge-small-en-v1.5` at 0.70 with `HF_HUB_OFFLINE=1` gave identical aggregates.

Runtime on a laptop CPU, including index builds for 17 source variants: bge-small 62 s for 14
thresholds, MiniLM 32 s. The dependency install took 16 s.

### BAAI/bge-small-en-v1.5 (384 dimensions)

| tau_rel | Recall@5 | Precision@5 | MRR | FP rate, irrelevant (17) | FP rate, insufficient (5) | FP rate, all (22) |
| --- | --- | --- | --- | --- | --- | --- |
| none | 0.948 | 0.249 | 0.873 | 1.000 | 1.000 | 1.000 |
| 0.30 to 0.50 | 0.948 | 0.249 | 0.873 | 1.000 | 1.000 | 1.000 |
| 0.55 | 0.948 | 0.253 | 0.873 | 0.941 | 0.800 | 0.909 |
| 0.60 | 0.926 | 0.250 | 0.851 | 0.882 | 0.400 | 0.773 |
| 0.65 | 0.915 | 0.307 | 0.851 | 0.471 | 0.000 | 0.364 |
| 0.66 (fine) | 0.904 | 0.338 | 0.851 | 0.294 | 0.000 | 0.227 |
| 0.68 (fine) | 0.837 | 0.405 | 0.796 | 0.118 | 0.000 | 0.091 |
| 0.69 (fine) | 0.837 | 0.429 | 0.796 | 0.118 | 0.000 | 0.091 |
| **0.70** | 0.770 | 0.403 | 0.752 | 0.000 | 0.000 | 0.000 |
| 0.72 (fine) | 0.670 | 0.394 | 0.641 | 0.000 | 0.000 | 0.000 |
| 0.75 | 0.526 | 0.380 | 0.507 | 0.000 | 0.000 | 0.000 |
| 0.80 | 0.200 | 0.167 | 0.189 | 0.000 | 0.000 | 0.000 |
| 0.85 | 0.044 | 0.044 | 0.044 | 0.000 | 0.000 | 0.000 |
| 0.90 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Top-1 relevance of negative queries: min 0.526, median 0.626, max 0.699. Top-1 relevance of
positive queries: min 0.60, most between 0.70 and 0.86.

### sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)

| tau_rel | Recall@5 | Precision@5 | MRR | FP rate, irrelevant (17) | FP rate, insufficient (5) | FP rate, all (22) |
| --- | --- | --- | --- | --- | --- | --- |
| none | 0.881 | 0.236 | 0.750 | 1.000 | 1.000 | 1.000 |
| 0.30 | 0.826 | 0.293 | 0.717 | 0.353 | 0.200 | 0.318 |
| 0.35 | 0.793 | 0.320 | 0.687 | 0.118 | 0.000 | 0.091 |
| 0.36 (fine) | 0.793 | 0.360 | 0.687 | 0.118 | 0.000 | 0.091 |
| **0.37** (fine) | 0.774 | 0.366 | 0.687 | 0.000 | 0.000 | 0.000 |
| 0.40 | 0.711 | 0.384 | 0.653 | 0.000 | 0.000 | 0.000 |
| 0.45 | 0.633 | 0.363 | 0.564 | 0.000 | 0.000 | 0.000 |
| 0.50 | 0.522 | 0.337 | 0.482 | 0.000 | 0.000 | 0.000 |
| 0.60 | 0.189 | 0.157 | 0.200 | 0.000 | 0.000 | 0.000 |
| 0.70 | 0.022 | 0.022 | 0.022 | 0.000 | 0.000 | 0.000 |
| 0.75 to 0.90 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Top-1 relevance of negative queries: min 0.130, median 0.242, max 0.368.

Precision@5 is low for every setting because most queries have one or two expected locations and
k is 5. Compare precision between rows, not against 1.0.

## Threshold proposal

**Pending approval by both developers (OD-11). Not set in `Settings`, `.env.example` or
`docs/decisions.md`.** The values come only from the Code RAG results above, not from the Knowledge
RAG thresholds.

| Model | `tau_rel` | `tau_conf` |
| --- | --- | --- |
| `BAAI/bge-small-en-v1.5` (OD-7 provisional model) | 0.70 | 0.76 |
| `sentence-transformers/all-MiniLM-L6-v2` (comparison) | 0.37 | 0.55 |

Justification for `tau_rel`:

- `tau_rel` is the lowest value at which no negative query returns a chunk. For bge-small that is
  0.70 (maximum negative top-1 relevance is 0.699). For MiniLM that is 0.37 (maximum 0.368).
- Below that point the false-positive rate rises quickly (bge: 0.09 at 0.68, 0.36 at 0.65). Above
  it recall falls quickly (bge: 0.77 at 0.70, 0.53 at 0.75), so the chosen value is the knee.
- The cost is recall: 0.948 to 0.770 for bge-small. If the agents tolerate some irrelevant chunks,
  0.66 to 0.68 (recall 0.84 to 0.90, irrelevant FP rate 0.12 to 0.29) is the alternative.

Justification for `tau_conf` (must be at least `tau_rel`; the retriever raises it to `tau_rel`
otherwise):

- The precision of the top-1 result rises slowly with relevance: for bge-small 0.80 at 0.70, 0.83 at
  0.74, 0.875 at 0.76, 0.89 at 0.80 (counted over queries whose top-1 relevance reaches the value).
- 0.76 gives top-1 precision 0.875 while 53% of the positive queries still count as confident.
  0.80 gives 0.89 but only 20% of positives stay confident, so almost everything would be
  reported as low confidence.
- For MiniLM, top-1 precision is about 0.70 at 0.37 to 0.50 and 0.79 at 0.55 (42% of positives
  confident), hence 0.55.

## Model comparison for OD-7 (still provisional)

At matching false-positive behavior (no negative query returns a chunk), bge-small keeps more
quality than MiniLM: Recall@5 0.770 against 0.774 is equal, but MRR is 0.752 against 0.687 and
Precision@5 is 0.403 against 0.366. Without a threshold bge-small is clearly better (Recall@5 0.948
against 0.881, MRR 0.873 against 0.750). bge-small's relevance scores are compressed into a narrow
band (negatives 0.53 to 0.70, positives 0.60 to 0.86), so its thresholds are more sensitive to small
changes than MiniLM's (negatives 0.13 to 0.37, positives 0.25 to 0.71). The data support keeping
`BAAI/bge-small-en-v1.5` as the provisional choice, with a small margin on this dataset. Both models
have 384 dimensions and need no `trust_remote_code`.

## Limitations

- The dataset is small (67 queries) and synthetic, built from one Java application and 16 scenario
  patches. Differences of a few points are within noise. One query moves recall by about 1 to 2
  points.
- Negative queries are only 22, so the chosen thresholds sit on the edge of the observed maximum
  (0.699 against 0.70 for bge-small). Another negative query could produce a false positive.
- The thresholds were tuned and measured on the same data, so the numbers are optimistic.
- Only Java, one chunker setting (80 lines) and `k` = 5 were tested.
- Results depend on the exact model revision downloaded from Hugging Face. The revision is not
  pinned in the report.
- The `dataset.path` field of a harness report holds the path as passed on the command line, which
  is absolute by default. The committed reports were rewritten to the relative path
  `datasets/dev_a/retrieval/queries.jsonl`.
