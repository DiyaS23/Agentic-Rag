---
{"doc_id": "KB-CB-003", "title": "Incompatible types and missing generated code", "doc_type": "guide", "categories": ["compilation_build"], "version": 1, "error_signatures": ["incompatible types", "cannot find symbol: method builder()"], "status": "active"}
---
# Incompatible types and missing generated code

Compilation fails on type errors or on methods that a code generator should have produced.

## Symptoms

`incompatible types: Optional<Order> cannot be converted to Order`, or `cannot find symbol: method builder()` on a class that uses Lombok.

## Causes

### Cause: API change returning a wrapper type

A library or internal API now returns `Optional` or a list.

### Cause: Annotation processor not on the compiler path

Lombok or MapStruct is declared with the wrong scope, so generated methods do not exist.

## Investigation

Read the full error and the declared type. Check the processor dependency and the `annotationProcessorPaths` of the compiler plugin.

## Fixes

Adapt the call site to the new return type. Declare the annotation processor with scope `provided` and add it to `annotationProcessorPaths`.

## Verification

Compile from a clean checkout (`mvn clean compile`).
