---
{"doc_id": "INC-2025-001", "title": "Build failed: cannot find symbol getCustomerName after rename", "doc_type": "incident", "categories": ["compilation_build"], "version": 1, "error_signatures": ["cannot find symbol", "symbol: method getCustomerName()"], "status": "active"}
---
## Symptoms

The pipeline failed in the compile step of the order service, minutes after a refactoring was merged.

## Error Signature

```
[ERROR] OrderMapper.java:[31,24] cannot find symbol
  symbol:   method getCustomerName()
  location: variable order of type com.acme.order.Order
```

## Root Cause

`Order.getCustomerName()` was renamed to `getBuyerName()`. One mapper class in another package was missed.

## Fix

Updated `OrderMapper` to call `getBuyerName()`.

## Verification

`mvn -q compile` passed locally and in the pipeline.

## Notes

A compile step in the pull request pipeline would have caught the rename earlier.
