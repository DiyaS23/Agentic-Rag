---
{"doc_id": "KB-CE-001", "title": "Application fails at start-up: environment variable is not set", "doc_type": "guide", "categories": ["config_env"], "version": 1, "error_signatures": ["Environment variable DB_URL is not set", "IllegalStateException: required configuration is missing", "Could not resolve placeholder"], "status": "active"}
---
# Application fails at start-up: environment variable is not set

The application or a test refuses to start because a required setting has no value.

## Symptoms

```
java.lang.IllegalStateException: Environment variable DB_URL is not set
```

## Causes

### Cause: Variable not defined in the workflow

The workflow `env:` block or the step never sets it.

### Cause: Variable defined with a different name

The workflow sets `DATABASE_URL`, the code reads `DB_URL`.

### Cause: Secret does not exist for this repository

The value comes from a repository secret that was not created.

## Investigation

Search the code for the exact variable name. Compare it with the `env:` blocks of the failing job and step. Check the list of secrets (names only).

## Fixes

Define the variable in the workflow with the name the code expects, or create the secret. Keep the application failing fast when a required value is missing.

## Verification

Re-run the failed job. The application starts and the next step runs.

## Notes

Never print secret values to diagnose the problem.
