---
{"doc_id": "INC-2025-032", "title": "apt-get install returned code 100: Unable to locate package", "doc_type": "incident", "categories": ["docker_build"], "version": 1, "error_signatures": ["E: Unable to locate package libfoo-dev", "returned a non-zero code: 100"], "status": "active"}
---
## Symptoms

A Dockerfile that installed `libfoo-dev` failed on a fresh runner but worked on a developer laptop with cached layers.

## Error Signature

```
E: Unable to locate package libfoo-dev
The command '/bin/sh -c apt-get install -y libfoo-dev' returned a non-zero code: 100
```

## Root Cause

`apt-get update` was in an earlier `RUN` layer that the fresh runner executed separately from the install, with a stale base image index.

## Fix

Combined `apt-get update` and `apt-get install` in one `RUN`.

## Verification

The build passed on a runner with no cache.
