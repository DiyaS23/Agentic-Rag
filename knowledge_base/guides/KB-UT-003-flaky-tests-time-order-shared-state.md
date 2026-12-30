---
{"doc_id": "KB-UT-003", "title": "Flaky tests caused by time, ordering and shared state", "doc_type": "guide", "categories": ["unit_test"], "version": 1, "error_signatures": ["Tests run: 12, Failures: 1", "passes locally fails in CI"], "status": "active"}
---
# Flaky tests caused by time, ordering and shared state

A test passes on a developer machine and fails on some CI runs without a code change.

## Symptoms

The same test fails intermittently. The failure message differs between runs, or the test passes when run alone.

## Causes

### Cause: Shared static state

A static field, a singleton or a cached value keeps data from a previous test. The result depends on test order.

### Cause: Real clock or sleep

The test uses the current time or a fixed sleep, so it fails on a slow runner.

### Cause: Parallel execution

Tests share a file, port or database table while the build runs them in parallel.

## Investigation

Run the class several times with a fixed random order. Run the failing test alone and then after the suspected neighbor. Search the test and the class under test for `static` fields and `Thread.sleep`.

## Fixes

Reset shared state in `@AfterEach`, inject a `Clock`, replace sleeps with explicit waits on a condition, and give each test its own temporary directory or port.

## Verification

Run the test class at least twenty times in a loop, in random order, with parallel execution enabled.
