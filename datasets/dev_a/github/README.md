# GitHub Actions fixtures (task 5.3)

One folder per scenario in `../scenarios/`, for repository `example-org/orders-service`:

- `run.json`: one `WorkflowRun` (`conclusion: failure`).
- `jobs.json`: a list of `WorkflowJob`. Successful and skipped jobs have no log.
- `logs/<job_id>.txt`: raw log of each failed job (GitHub timestamp prefixes, ANSI colour codes, `##[group]` markers, `##[error]` lines).

Job names match `failed_jobs` in the scenario's `scenario.json`. Run IDs and job IDs are unique across the dataset.
Stack frames and compiler locations use file names and line numbers of the patched source (`expected_locations`).

## Fake secrets

Several logs print an env block with synthetic secrets for the redaction tests:
`GITHUB_TOKEN: ghp_FAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE` (`ghp_` plus 36 characters) and
`AWS_ACCESS_KEY_ID: AKIAFAKEFAKEFAKEFAKE` (`AKIA` plus 16 characters). Both are fake and never valid.
Secret scans (5.5) must allow-list the `FAKE` marker.

## Scenario IDs

Run `7100000001 + n` and job IDs `8100000000 + 10 * n + k` (n = scenario index in creation order, k = job position starting at 1). `missing_dependency_artifact_not_found` was added last (run `7100000016`, jobs `8100000151` to `8100000153`), and `ambiguous_commons_lang3_removed` keeps the IDs it had before it was renamed (run `7100000009`, jobs `8100000081` to `8100000083`), so scenario names no longer follow alphabetical order. `unsupported_python_release_script_failure` (run `7100000017`, jobs `8100000161` to `8100000164`) and `unsupported_node_lint_failure` (run `7100000018`, jobs `8100000171` to `8100000174`) were added after that. Read `run.json` and `jobs.json` for the actual values.

## Error fixtures

`_errors/manifest.json` lists the scripted errors: 404, 403, 429 (with `retry-after` and `x-ratelimit-reset`), timeout, expired log (410), empty log, oversized log and binary log. Each entry has `operation`, `kind`, `status`, `headers`, `body` and the expected error. The oversized log is generated from `body_recipe` (about 9 MB, not committed). `empty_log.txt` and `binary_log.bin` are small files.

## Loading into `FakeGitHubClient`

```python
import json
from pathlib import Path
from buildsage.contracts.pipeline import WorkflowJob, WorkflowRun
from buildsage.contracts.testing.fake_github import FakeGitHubClient


def load(scenario_dir: Path) -> FakeGitHubClient:
    run = WorkflowRun.model_validate(json.loads((scenario_dir / "run.json").read_text()))
    jobs = [
        WorkflowJob.model_validate(j) for j in json.loads((scenario_dir / "jobs.json").read_text())
    ]
    logs = {int(p.stem): p.read_bytes() for p in (scenario_dir / "logs").glob("*.txt")}
    return FakeGitHubClient(runs=[run], jobs={run.run_id: jobs}, logs=logs)
```

Failed jobs: `FailedJob.from_workflow_job(job)` for each job with `job.is_failure`.
