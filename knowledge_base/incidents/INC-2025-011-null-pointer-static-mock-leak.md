---
{"doc_id": "INC-2025-011", "title": "NullPointerException in PricingService test caused by leaked static mock", "doc_type": "incident", "categories": ["unit_test"], "version": 1, "error_signatures": ["java.lang.NullPointerException", "PricingService.applyDiscount(PricingService.java:58)"], "status": "active"}
---
## Symptoms

`PricingServiceTest.applyDiscount_ShouldReduceTotal` failed only when the whole suite ran. Alone it passed.

## Error Signature

```
java.lang.NullPointerException
	at com.acme.pricing.PricingService.applyDiscount(PricingService.java:58)
```

## Root Cause

An earlier test registered a static mock of `DiscountCatalog` and did not close it. The catalog returned null for the later test. The cause was shared static state, not a missing test object.

## Fix

Wrapped the static mock in try-with-resources so that it is closed after each test.

## Verification

The suite passed ten times in a row in random order.

## Notes

Same exception text as other NullPointerException incidents but a different cause.
