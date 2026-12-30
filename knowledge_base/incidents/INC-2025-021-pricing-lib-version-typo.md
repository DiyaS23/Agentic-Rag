---
{"doc_id": "INC-2025-021", "title": "Could not find artifact pricing-lib: version typo 2.3.11", "doc_type": "incident", "categories": ["missing_dependency"], "version": 1, "error_signatures": ["Could not find artifact com.acme:pricing-lib:jar:2.3.11", "Could not resolve dependencies for project"], "status": "active"}
---
## Symptoms

Dependency resolution failed for a service that had built the day before.

## Error Signature

```
Could not find artifact com.acme:pricing-lib:jar:2.3.11 in internal
```

## Root Cause

A merge conflict resolution turned version 2.3.1 into 2.3.11, which was never published. The credentials were fine. This looks the same as an authentication problem in the log.

## Fix

Corrected the version in the `pom.xml`.

## Verification

The next pipeline passed the resolve step.
