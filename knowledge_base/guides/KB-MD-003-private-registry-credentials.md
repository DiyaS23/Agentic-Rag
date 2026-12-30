---
{"doc_id": "KB-MD-003", "title": "Private registry credentials and unreachable mirrors", "doc_type": "guide", "categories": ["missing_dependency", "config_env"], "version": 1, "error_signatures": ["401 Unauthorized", "Could not transfer artifact", "Connection timed out"], "status": "active"}
---
# Private registry credentials and unreachable mirrors

Dependencies are published, but the runner cannot fetch them.

## Symptoms

`Could not transfer artifact com.acme:pricing-lib:pom:2.3.1 from/to internal (...): status code: 401, reason phrase: Unauthorized`.

## Causes

### Cause: Expired or missing token

The CI secret that holds the repository credentials expired or was never created for this repository.

### Cause: Mirror unreachable

The runner cannot reach the internal mirror because of network policy.

## Investigation

Check the date of the secret. Try to fetch the artifact URL with a read-only token from a trusted shell. Check the runner network settings.

## Fixes

Rotate the secret and update `settings.xml` generation in the workflow. Do not put credentials in the repository.

## Verification

`mvn dependency:resolve` passes in the pipeline.
