---
{"doc_id": "KB-DK-002", "title": "Base image pull errors: manifest unknown and rate limits", "doc_type": "guide", "categories": ["docker_build"], "version": 1, "error_signatures": ["manifest unknown", "pull access denied", "toomanyrequests"], "status": "active"}
---
# Base image pull errors: manifest unknown and rate limits

The `FROM` line cannot be resolved.

## Symptoms

```
failed to solve: eclipse-temurin:17.0.2-jre: manifest unknown
```

or `toomanyrequests: You have reached your pull rate limit`.

## Causes

### Cause: Tag does not exist or was removed

The tag was misspelled or the publisher deleted it.

### Cause: Anonymous pull rate limit

Many pipelines pull from the same address without logging in.

### Cause: Private image without login

The image needs credentials.

## Fixes

Pin an existing, specific tag (and preferably a digest). Log in to the registry with a CI secret, or use an internal mirror.

## Verification

`docker pull <image>:<tag>` works from the runner, then the build passes.
