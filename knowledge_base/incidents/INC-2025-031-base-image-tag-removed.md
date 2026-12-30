---
{"doc_id": "INC-2025-031", "title": "manifest unknown: base image tag removed by publisher", "doc_type": "incident", "categories": ["docker_build"], "version": 1, "error_signatures": ["manifest unknown", "eclipse-temurin:17.0.2-jre"], "status": "active"}
---
## Symptoms

Image builds that worked for months began to fail at the `FROM` line in every service.

## Error Signature

```
failed to solve: eclipse-temurin:17.0.2-jre: manifest unknown
```

## Root Cause

The publisher removed an old patch tag. The Dockerfiles referenced that exact tag.

## Fix

Updated the Dockerfiles to a maintained tag (17-jre) and recorded the digest in the build arguments.

## Verification

All service images built again.
