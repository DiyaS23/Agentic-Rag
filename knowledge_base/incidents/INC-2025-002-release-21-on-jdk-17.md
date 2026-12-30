---
{"doc_id": "INC-2025-002", "title": "Compiler release 21 not supported on the runner JDK 17", "doc_type": "incident", "categories": ["compilation_build"], "version": 1, "error_signatures": ["release version 21 not supported"], "status": "active"}
---
## Symptoms

All builds of the billing service failed after the project moved to Java 21.

## Error Signature

```
[ERROR] Fatal error compiling: error: release version 21 not supported
```

## Root Cause

The workflow still installed JDK 17 in its setup step.

## Fix

Changed `java-version` to 21 in the workflow.

## Verification

The compile step passed and `mvn -version` printed Java 21.
