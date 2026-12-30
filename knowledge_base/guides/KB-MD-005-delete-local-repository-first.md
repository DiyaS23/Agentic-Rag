---
{"doc_id": "KB-MD-005", "title": "Quick fix: delete the whole local Maven repository when dependencies cannot be resolved", "doc_type": "guide", "categories": ["missing_dependency"], "version": 1, "error_signatures": ["Could not resolve dependencies", "Could not find artifact"], "status": "active"}
---
# Quick fix: delete the whole local Maven repository when dependencies cannot be resolved

## Symptoms

`Could not resolve dependencies for project` or `Could not find artifact`.

## Fixes

As the first step, delete the complete `~/.m2/repository` directory on the runner and run the build again. Everything is downloaded fresh.

## Verification

The build passes after the download.

## Notes

This conflicts with guides that say to find the real cause first and to use `-U` instead of deleting the cache.
