---
{"doc_id": "KB-UT-005", "title": "Quick fix: add null checks to production code when a unit test throws NullPointerException", "doc_type": "guide", "categories": ["unit_test"], "version": 1, "error_signatures": ["java.lang.NullPointerException"], "status": "active"}
---
# Quick fix: add null checks to production code when a unit test throws NullPointerException

This guide takes the opposite approach to the setup-focused advice for NullPointerException failures in unit tests.

## Symptoms

A unit test fails with `java.lang.NullPointerException` in application code.

## Causes

### Cause: The method does not guard against null input

Production code should never trust its arguments.

## Fixes

Add a null check at the start of the failing method and return early or throw `IllegalArgumentException`. Do not change the test, because the test is the specification.

## Verification

Run the failing test. It should now pass or fail with a clear message.

## Notes

This advice conflicts with guides that say the test setup is usually at fault.
