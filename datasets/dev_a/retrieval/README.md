# Code retrieval queries (task 5.4)

`queries.jsonl` holds one JSON object per line. The code retrieval evaluation (task 10.4) indexes
`datasets/dev_a`, runs each query and compares the results with `expected`. Task 5.5 validates the file.

## Record schema

| Field | Meaning |
|---|---|
| `query_id` | Unique ID, `q_<group>_<nnn>`. |
| `text` | Query text for `RetrievalQuery.text`. |
| `kind` | `relevant`, `irrelevant`, `insufficient_evidence` or `duplicate_symbol`. |
| `category` | A `FailureCategory` value, or `null` when the query is not tied to one category. |
| `scenario_id` | A folder name in `../scenarios/`, or `null` for the base app. |
| `filters` | Optional `CodeFilters` fields: `is_test`, `path_prefix`, `chunk_kinds`. Absent means no filter. |
| `expected` | A list of `{path, start_line, end_line, symbol}`, or the string `"none"`. |
| `notes` | Short explanation. |

Paths are relative to `datasets/dev_a/java_app/`. Line numbers are 1-based and inclusive.
When `scenario_id` is `null` they refer to the base app. When a scenario is given they refer to the
base app after applying that scenario's `patch.diff` (the same convention as `scenario.json`).

`symbol` is `Class.member` for Java files. For configuration files (`pom.xml`, `Dockerfile`,
`application.properties`, `.github/workflows/ci.yml`) it is a literal token that appears inside the range.

## Kinds

- `relevant`: `expected` lists one or more locations. Every category has at least three relevant queries.
- `duplicate_symbol`: the symbol is defined in several classes (`save`, `findById`, `getId`, `findAll`, ...).
  `expected` lists every definition. A result matching any of them is a hit.
- `irrelevant`: asks about something the app does not contain (Kafka, GraphQL, Helm, Django, ...), or
  uses a filter that excludes the files that would otherwise match. `expected` is `"none"`.
- `insufficient_evidence`: failure descriptions with no code signal (exit code 137, runner lost,
  timeout). `expected` is `"none"`.

For `expected: "none"`, any result counted as returned (above `tau_rel`) is a false positive.

## Matching rule

A retrieved chunk matches an expected location when it has the same `path` and its
`[start_line, end_line]` overlaps `[start_line, end_line]` of the expected location
(`chunk.start <= expected.end and expected.start <= chunk.end`). A query counts as a hit
when at least one retrieved chunk matches at least one expected location.
