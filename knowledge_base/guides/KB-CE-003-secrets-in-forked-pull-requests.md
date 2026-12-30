---
{"doc_id": "KB-CE-003", "title": "Repository secrets are empty in workflows from forked pull requests", "doc_type": "guide", "categories": ["config_env"], "version": 1, "error_signatures": ["secret is empty", "Input required and not supplied: token"], "status": "active"}
---
# Repository secrets are empty in workflows from forked pull requests

## Symptoms

`Input required and not supplied: token` or an empty variable, only on pull requests from forks.

## Causes

### Cause: GitHub does not pass secrets to fork workflows

This is a security feature, not a bug.

## Fixes

Skip the secret-dependent step for forks (`if: github.event.pull_request.head.repo.full_name == github.repository`), or use a separate trusted workflow. Do not expose secrets to untrusted code.

## Verification

The fork pull request runs without the secret-dependent step and the repository pull request still runs it.
