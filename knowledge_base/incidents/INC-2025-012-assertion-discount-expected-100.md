---
{"doc_id": "INC-2025-012", "title": "Assertion expected 100 but was 90 after discount rule change", "doc_type": "incident", "categories": ["unit_test"], "version": 1, "error_signatures": ["AssertionFailedError: expected: <100> but was: <90>"], "status": "active"}
---
## Symptoms

`InvoiceTotalTest.total_ShouldIncludeTax` failed with `expected: <100> but was: <90>` after the pricing team shipped a ten percent loyalty discount.

## Error Signature

```
org.opentest4j.AssertionFailedError: expected: <100> but was: <90>
```

## Root Cause

The expected value in the test was written before the discount rule existed. The production behavior was correct.

## Fix

Updated the expected total to 90 and added a second test for customers without loyalty status.

## Verification

Both tests passed in the next pipeline run.
