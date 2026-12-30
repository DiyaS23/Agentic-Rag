---
{"doc_id": "INC-2025-003", "title": "Lombok builder() not found because annotation processor was removed", "doc_type": "incident", "categories": ["compilation_build"], "version": 1, "error_signatures": ["cannot find symbol: method builder()", "symbol: class OrderBuilder"], "status": "active"}
---
## Symptoms

Compilation failed with `cannot find symbol: method builder()` in three classes that had compiled the day before.

## Error Signature

```
[ERROR] cannot find symbol
  symbol:   method builder()
  location: class com.acme.order.Order
```

## Root Cause

A dependency cleanup removed Lombok from `annotationProcessorPaths`. The symptom looks like a typo or a rename, but the symbol existed only through code generation.

## Fix

Restored Lombok in `annotationProcessorPaths`.

## Verification

`mvn clean compile` passed.
