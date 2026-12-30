---
{"doc_id": "KB-MD-002", "title": "NoClassDefFoundError caused by a missing or excluded transitive dependency", "doc_type": "guide", "categories": ["missing_dependency"], "version": 1, "error_signatures": ["java.lang.NoClassDefFoundError", "ClassNotFoundException", "jakarta.validation"], "status": "active"}
---
# NoClassDefFoundError caused by a missing or excluded transitive dependency

The build compiles but the application or a test fails at run time because a class is not on the classpath.

## Symptoms

```
java.lang.NoClassDefFoundError: jakarta/validation/ConstraintViolation
Caused by: java.lang.ClassNotFoundException: jakarta.validation.ConstraintViolation
```

## Causes

### Cause: A dependency was excluded

An `<exclusion>` removed a library that another dependency still needs.

### Cause: Scope is too narrow

The artifact is declared as `test` or `provided` but is needed at run time.

### Cause: Version conflict

Two versions of a library are on the path and the wrong one wins.

## Investigation

Run `mvn dependency:tree -Dincludes=jakarta.validation`. Look for `omitted for conflict` and for exclusions.

## Fixes

Declare the artifact explicitly with the scope `compile` or `runtime`, or remove the exclusion. Pin one version with `dependencyManagement`.

## Verification

The dependency tree shows the artifact once, and the failing test passes.
