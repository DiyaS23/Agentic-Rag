---
{"doc_id": "INC-2025-020", "title": "Could not find artifact pricing-lib because repository token expired", "doc_type": "incident", "categories": ["missing_dependency"], "version": 1, "error_signatures": ["Could not find artifact com.acme:pricing-lib:jar:2.3.1", "Could not resolve dependencies for project"], "status": "active"}
---
## Symptoms

The pricing service failed in the dependency resolution step. Other services built fine.

## Error Signature

```
Could not resolve dependencies for project com.acme:pricing-service:jar:1.0:
Could not find artifact com.acme:pricing-lib:jar:2.3.1 in internal
```

## Root Cause

The artifact exists. The CI token for the private repository had expired, and the repository answered as if the artifact did not exist.

## Fix

Created a new read-only token, stored it as a CI secret and re-ran the pipeline.

## Verification

`mvn dependency:resolve` passed.
