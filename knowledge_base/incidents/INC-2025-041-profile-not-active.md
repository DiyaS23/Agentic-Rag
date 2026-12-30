---
{"doc_id": "INC-2025-041", "title": "Could not resolve placeholder spring.datasource.url: CI profile not active", "doc_type": "incident", "categories": ["config_env"], "version": 1, "error_signatures": ["Could not resolve placeholder 'spring.datasource.url'"], "status": "active"}
---
## Symptoms

The application context failed to load in the test step.

## Error Signature

```
java.lang.IllegalArgumentException: Could not resolve placeholder 'spring.datasource.url' in value "${spring.datasource.url}"
```

## Root Cause

The key existed only in `application-ci.properties`. The workflow did not set `SPRING_PROFILES_ACTIVE`.

## Fix

Set `SPRING_PROFILES_ACTIVE=ci` in the job environment.

## Verification

The context loaded.
