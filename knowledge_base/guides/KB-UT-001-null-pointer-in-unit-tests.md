---
{"doc_id": "KB-UT-001", "title": "Troubleshooting NullPointerException in unit tests", "doc_type": "guide", "categories": ["unit_test"], "version": 2, "error_signatures": ["java.lang.NullPointerException", "Cannot invoke \"Customer.getId()\" because \"customer\" is null"], "status": "active"}
---
# Troubleshooting NullPointerException in unit tests

A unit test fails with a NullPointerException raised inside the class under test, not inside the test framework.

## Symptoms

The CI log shows a failed test, a stack trace that starts in application code, and a message such as `Cannot invoke "Customer.getId()" because "customer" is null`.

```
[ERROR] createOrder_ShouldReturnOrder  Time elapsed: 0.02 s  <<< ERROR!
java.lang.NullPointerException: Cannot invoke "Customer.getId()" because "customer" is null
	at com.acme.order.OrderService.createOrder(OrderService.java:42)
```

## Causes

### Cause: Test data was never created

The test calls the method with a variable that the test setup did not initialize. This is the most common cause when the failure appears right after a new test was added.

### Cause: Mock not configured or not injected

A collaborator is a mock whose method returns null because no `when(...).thenReturn(...)` was declared, or the mock was created but never injected into the class under test.

### Cause: Repository returns an empty result

A lookup method returned null for an unknown key because the fixture row is missing.

## Investigation

1. Read the first application frame of the stack trace and open that line.
2. Find which expression is null on that line.
3. Trace that value back into the test: where is it created, and is that code executed?

## Fixes

Initialize the object in the test setup (`@BeforeEach`) or build it with a test data builder. If the value comes from a mock, declare the stubbing and make sure the mock is injected (for example with `@InjectMocks`). Fix the test first. Production code should only change if the null is a legitimate input that the method must handle.

## Verification

Re-run the single failing test, then the whole test class. The test must pass without changes to unrelated tests.

## Notes

Do not silence the error by catching NullPointerException in the test.
