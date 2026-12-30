---
{"doc_id": "KB-DK-001", "title": "Docker build: COPY failed, file not found in build context", "doc_type": "guide", "categories": ["docker_build"], "version": 1, "error_signatures": ["COPY failed: file not found in build context", "failed to compute cache key", "\"/target/app.jar\": not found"], "status": "active"}
---
# Docker build: COPY failed, file not found in build context

A `COPY` or `ADD` instruction refers to a path that is not in the build context.

## Symptoms

```
Step 6/9 : COPY target/app.jar /app/app.jar
COPY failed: file not found in build context or excluded by .dockerignore: stat target/app.jar: file does not exist
```

## Causes

### Cause: The artifact was not built yet

The Docker step runs before the Maven package step, so `target/app.jar` does not exist.

### Cause: Excluded by .dockerignore

A `.dockerignore` rule such as `target/` removes the file from the context.

### Cause: Wrong build context

`docker build` was started in a different directory from the one the paths assume.

## Investigation

List the directory before the Docker step. Read `.dockerignore`. Check the context argument of the `docker build` command.

## Fixes

Run the package step first, remove the ignore rule or copy a different path, and pass the correct context.

## Verification

`docker build` completes and the image starts.
