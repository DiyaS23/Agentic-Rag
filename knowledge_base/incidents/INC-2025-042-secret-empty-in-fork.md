---
{"doc_id": "INC-2025-042", "title": "Empty registry token in a pull request from a fork", "doc_type": "incident", "categories": ["config_env", "missing_dependency"], "version": 1, "error_signatures": ["Input required and not supplied: token", "401 Unauthorized"], "status": "active"}
---
## Symptoms

A contributor's pull request failed in the login step. Pull requests from team members passed.

## Error Signature

```
Error: Input required and not supplied: token
```

## Root Cause

Secrets are not passed to workflows triggered from forks. The token input was therefore empty.

## Fix

Skipped the login and publish steps for forks.

## Verification

The fork's pull request completed the build and test steps.
