---
{"doc_id": "INC-2025-030", "title": "Docker COPY target/app.jar failed because package ran later", "doc_type": "incident", "categories": ["docker_build"], "version": 1, "error_signatures": ["COPY failed: file not found in build context", "stat target/app.jar: file does not exist"], "status": "active"}
---
## Symptoms

The image build of the shipping service failed after the workflow was reorganized.

## Error Signature

```
COPY failed: file not found in build context or excluded by .dockerignore: stat target/app.jar: file does not exist
```

## Root Cause

The reorganized workflow moved the Docker step above the Maven package step.

## Fix

Moved the Docker build step after `mvn package`.

## Verification

The image built and the container started.
