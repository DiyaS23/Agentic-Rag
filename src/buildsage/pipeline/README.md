# pipeline
**Responsibility.** The deterministic CI front end (Developer A): collect failed runs, jobs and raw
logs from GitHub (read only), turn raw logs into redacted, segmented evidence, and classify each
failed job by rules. No LLM and no Code RAG here. It depends only on the shared contracts and
`buildsage.common`.
| Module | Task | Purpose |
|---|---|---|
| `github/client.py` | 6.1 | `HttpGitHubClient`: GET only, token only in the `Authorization` header, manual redirects, retries |
| `github/identifiers.py` | 6.2 | guard for repository and run/job identifiers before any request |
| `github/runs.py` | 6.4 | `RunCollector`: failed runs, one run |
| `github/jobs.py` | 6.6 | `JobCollector`: failed jobs of a run |
| `github/logs.py` | 6.6 | `LogCollector`: raw log bytes to a caller-provided `LogSink`, `PipelineLog` or `MissingLog` |
| `github/errors.py` | 6.1 | maps HTTP responses to the shared typed errors |
| `logs/normalize.py` | 7.1 | streaming normalization (line endings, ANSI) |
| `logs/patterns.py`, `logs/segmenter.py` | 7.2 | data-driven error patterns, windowed segments |
| `logs/processor.py` | 7.3 | `LogProcessor.process`: raw bytes to `ProcessedLog` plus evidence, redaction on segment text |
| `classification/rules.py` | 8.1 | `RuleTable`: classification rules as data, extensible with `register` |
| `classification/classifier.py` | 8.2 | `classify_job`, `classify_jobs`: classified, ambiguous, unsupported, unclassified |
**Interface.** The collectors take a `GitHubClient` (protocol), so tests use a fake. Raw logs are
only handled as bytes, stored unmodified, and truncated at `Settings.max_log_bytes` (OD-12,
provisional). `LogProcessor` keeps `run_id`, `job_id`, `log_sha256` and the original line range on
every segment, so a segment resolves back to the raw log. The classifier uses rules only
(`method="rules"`; the LLM tie-break Q-1 is pending). Which later steps run for an `unsupported` job
is decided by orchestration (OD-18).
**Config.** `Settings.github_token` (a `SecretStr`, never logged), `github_api_base_url` (HTTPS
only), `github_timeout_s`, `github_max_retries`, `github_max_runs`, `max_log_bytes`.
**Errors.** Typed `BuildSageError`s from `buildsage.common.errors` (authentication, rate limit,
not found, timeout, and others). Messages carry a short redacted snippet, never a header or the
token.
**Test.** `uv run pytest tests/pipeline`. Everything runs offline against fakes and the fixtures in
`datasets/dev_a/github`.
