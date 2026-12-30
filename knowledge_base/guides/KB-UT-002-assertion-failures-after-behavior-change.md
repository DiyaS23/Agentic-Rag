---
{"doc_id": "KB-UT-002", "title": "Fixing assertion failures after a behavior change", "doc_type": "guide", "categories": ["unit_test"], "version": 1, "error_signatures": ["org.opentest4j.AssertionFailedError: expected: <100> but was: <90>", "AssertionError"], "status": "active"}
---
# Fixing assertion failures after a behavior change

An assertion compares an expected value with an actual value and they differ.

## Symptoms

The log contains `AssertionFailedError: expected: <100> but was: <90>` and the failing test name. No exception comes from application code.

## Causes

### Cause: The expectation is outdated

A deliberate change in business rules (for example a new discount) changed the correct result. The test still expects the old value.

### Cause: A regression

The code change broke behavior that the test correctly protects.

### Cause: Rounding or time-zone differences

Floating point rounding, locale or time zone make the value differ only on the CI machine.

## Investigation

Compare the commit that touched the production code with the one that touched the test. Decide whether the new behavior is intended by reading the change description. Run the test locally with the CI locale and time zone.

## Fixes

If the new behavior is intended, update the expected value and explain why in the commit message. If it is a regression, fix the production code. For rounding problems, compare with a tolerance or use `BigDecimal`.

## Verification

Run the failing test and the tests of the same class. Check that no other test depended on the old value.
