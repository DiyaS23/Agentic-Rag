---
{"doc_id": "INC-2025-010", "title": "createOrder_ShouldReturnOrder fails with null customer", "doc_type": "incident", "categories": ["unit_test"], "version": 1, "error_signatures": ["java.lang.NullPointerException: Cannot invoke \"Customer.getId()\" because \"customer\" is null", "OrderService.createOrder(OrderService.java:42)"], "status": "active"}
---
## Symptoms

The pipeline of the order service failed after a new test was added. `createOrder_ShouldReturnOrder` threw a NullPointerException in `OrderService.createOrder`.

## Error Signature

```
java.lang.NullPointerException: Cannot invoke "Customer.getId()" because "customer" is null
	at com.acme.order.OrderService.createOrder(OrderService.java:42)
```

## Root Cause

The new test passed a `Customer` variable that was declared but never assigned. The setup method created the product fixture only.

## Fix

Created a `Customer` in `@BeforeEach` with a test data builder and passed it to `createOrder`.

## Verification

The failing test passed, and the full `OrderServiceTest` class passed on the next pipeline run.

## Notes

No production change was needed.
