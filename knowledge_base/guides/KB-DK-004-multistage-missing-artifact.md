---
{"doc_id": "KB-DK-004", "title": "Multi-stage build: artifact missing from the builder stage", "doc_type": "guide", "categories": ["docker_build"], "version": 1, "error_signatures": ["COPY --from=builder", "invalid from flag value builder"], "status": "active"}
---
# Multi-stage build: artifact missing from the builder stage

## Symptoms

`COPY --from=builder /app/target/app.jar /app.jar` fails because the file or the stage is missing.

## Causes

### Cause: Stage name misspelled

`FROM maven AS build` but `COPY --from=builder`.

## Notes

No fix or verification has been written yet. This guide is incomplete.
