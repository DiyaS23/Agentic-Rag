---
{"doc_id": "KB-CB-004", "title": "Quick fix: lower the compiler release so the build passes", "doc_type": "guide", "categories": ["compilation_build"], "version": 1, "error_signatures": ["invalid target release", "release version 21 not supported"], "status": "active"}
---
# Quick fix: lower the compiler release so the build passes

For urgent builds that fail with a release version error.

## Symptoms

`release version 21 not supported` or `invalid target release`.

## Fixes

Set `maven.compiler.release` to 8 in the `pom.xml`. The build then passes on any JDK.

## Verification

The compile step passes.

## Notes

This advice conflicts with guides that say to align the JDK in the workflow and not to downgrade the project.
