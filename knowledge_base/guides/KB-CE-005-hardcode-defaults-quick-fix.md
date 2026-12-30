---
{"doc_id": "KB-CE-005", "title": "Quick fix: hardcode default values so missing variables never stop the build", "doc_type": "guide", "categories": ["config_env"], "version": 1, "error_signatures": ["Environment variable DB_URL is not set", "Could not resolve placeholder"], "status": "active"}
---
# Quick fix: hardcode default values so missing variables never stop the build

## Symptoms

`Environment variable DB_URL is not set` stops the start-up.

## Fixes

Write a default value (for example the staging database URL and its password) into `application.properties` so that the variable is never missing.

## Verification

The application starts.

## Notes

This conflicts with guides that say to keep failing fast and never to store credentials in the repository.
