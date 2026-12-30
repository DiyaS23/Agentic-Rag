---
{"doc_id": "KB-UT-004", "title": "Mockito stubbing and injection problems", "doc_type": "guide", "categories": ["unit_test"], "version": 1, "error_signatures": ["UnnecessaryStubbingException", "Wanted but not invoked"], "status": "active"}
---
# Mockito stubbing and injection problems

Tests that use Mockito fail with strict stubbing errors or with a null returned from a mock.

## Symptoms

`UnnecessaryStubbingException`, `Wanted but not invoked`, or a NullPointerException on an object that should come from a mock.

## Causes

### Cause: Stub declared but never used

The production code path changed, so the stubbed call no longer happens.

### Cause: Mock not injected

The field is annotated `@Mock` but the test class lacks `@ExtendWith(MockitoExtension.class)`, so the field stays null.

## Investigation

Check the runner annotation of the test class. Compare the stubbed methods with the calls made by the current production code.

## Fixes

Add the extension or call `MockitoAnnotations.openMocks(this)`. Remove stubs that are no longer needed.
