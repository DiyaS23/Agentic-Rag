## What and why

<!-- One or two sentences. Link the task ID from tasks.md (for example "Task 2.3") and the requirements it covers. -->

## Type of change

- [ ] Developer A area
- [ ] Developer B area
- [ ] Shared area (needs both developers' approval)
- [ ] Contract change (touches only `src/buildsage/contracts/` and matching fixtures)

## Checklist

- [ ] Tests added or updated (success, failure and edge cases), and they pass locally
- [ ] `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy` pass
- [ ] Contracts unchanged, **or** `SCHEMA_VERSION` bumped with a migration note for breaking changes
- [ ] No secrets, tokens or real credentials in code, fixtures, logs or docs
- [ ] No new dependency without approval from both developers (and it is free and local)
- [ ] No paid service, hosted model or network call in the offline test suite
- [ ] Requirements referenced (FR/NFR numbers)
- [ ] Ownership respected: I did not edit the other developer's directories
- [ ] Docs updated (module README, root README, decision notes) where behavior changed

## Contract changes (delete if not applicable)

- Models changed:
- Breaking? (yes/no) and new `SCHEMA_VERSION`:
- Migration note:
- Both developers have approved this PR: [ ] A  [ ] B

## How to verify

<!-- Commands or steps the reviewer can run. -->
