---
{"doc_id": "INC-2025-022", "title": "NoClassDefFoundError jakarta.validation after dependency exclusion", "doc_type": "incident", "categories": ["missing_dependency"], "version": 1, "error_signatures": ["java.lang.NoClassDefFoundError: jakarta/validation/ConstraintViolation"], "status": "active"}
---
## Symptoms

Tests passed locally and failed in the pipeline with a missing class at start-up.

## Error Signature

```
java.lang.NoClassDefFoundError: jakarta/validation/ConstraintViolation
```

## Root Cause

A cleanup commit added an exclusion for `jakarta.validation-api` to a web starter. The class was still needed at run time by the application code.

## Fix

Removed the exclusion.

## Verification

`mvn dependency:tree` listed the artifact and the tests passed.
