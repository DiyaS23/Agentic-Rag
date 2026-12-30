---
{"doc_id": "INC-2025-040", "title": "Start-up failed: Environment variable DB_URL is not set in the test job", "doc_type": "incident", "categories": ["config_env"], "version": 1, "error_signatures": ["Environment variable DB_URL is not set", "IllegalStateException"], "status": "active"}
---
## Symptoms

The integration test job of the inventory service failed in the first second of the test run.

## Error Signature

```
java.lang.IllegalStateException: Environment variable DB_URL is not set
```

## Root Cause

The workflow defined `DATABASE_URL`. The code read `DB_URL`. A refactoring had renamed the variable in the code only.

## Fix

Renamed the variable in the workflow to `DB_URL`.

## Verification

The integration tests started and passed.
