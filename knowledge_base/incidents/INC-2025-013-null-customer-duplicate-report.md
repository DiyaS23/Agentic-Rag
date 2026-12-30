---
{"doc_id": "INC-2025-013", "title": "Duplicate report: createOrder test fails with null customer", "doc_type": "incident", "categories": ["unit_test"], "version": 1, "error_signatures": ["java.lang.NullPointerException: Cannot invoke \"Customer.getId()\" because \"customer\" is null"], "status": "active"}
---
## Symptoms

A second team reported the same `createOrder_ShouldReturnOrder` NullPointerException on their branch.

## Error Signature

```
java.lang.NullPointerException: Cannot invoke "Customer.getId()" because "customer" is null
```

## Root Cause

Same as INC-2025-010: the test never created the customer. This record exists because the incident was filed twice.

## Fix

Cherry-picked the test fix from INC-2025-010.

## Verification

The test passed after the cherry-pick.
