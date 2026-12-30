---
{"doc_id": "KB-DK-003", "title": "RUN step exits with a non-zero code during package installation", "doc_type": "guide", "categories": ["docker_build"], "version": 1, "error_signatures": ["The command '/bin/sh -c apt-get install' returned a non-zero code: 100", "E: Unable to locate package", "returned a non-zero code"], "status": "active"}
---
# RUN step exits with a non-zero code during package installation

A `RUN` instruction fails while the image installs packages.

## Symptoms

```
E: Unable to locate package libfoo-dev
The command '/bin/sh -c apt-get install -y libfoo-dev' returned a non-zero code: 100
```

## Causes

### Cause: Package index not updated

`apt-get update` is missing or was cached in an old layer.

### Cause: Package name differs on this base image

The distribution version renamed the package.

### Cause: Network failure during the step

A mirror is temporarily unreachable.

## Fixes

Run `apt-get update && apt-get install -y ...` in the same `RUN`. Check the package name for the base image. Retry the build to rule out a network failure.

## Verification

The image builds and the installed tool runs in a test container.
