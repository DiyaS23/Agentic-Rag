---
{"doc_id": "KB-DK-005", "title": "Quick fix: use the latest tag when a base image tag cannot be found", "doc_type": "guide", "categories": ["docker_build"], "version": 1, "error_signatures": ["manifest unknown"], "status": "active"}
---
# Quick fix: use the latest tag when a base image tag cannot be found

## Symptoms

`manifest unknown` on the `FROM` line.

## Fixes

Replace the tag with `latest`. The newest image always exists.

## Verification

The pull succeeds.

## Notes

This conflicts with guides that say to pin a specific tag for reproducible builds.
