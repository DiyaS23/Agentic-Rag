---
{"doc_id": "KB-CE-002", "title": "Placeholder cannot be resolved because the wrong profile is active", "doc_type": "guide", "categories": ["config_env"], "version": 1, "error_signatures": ["Could not resolve placeholder 'spring.datasource.url'", "IllegalArgumentException: Could not resolve placeholder"], "status": "active"}
---
# Placeholder cannot be resolved because the wrong profile is active

A configuration key is defined in a profile that is not active in CI.

## Symptoms

```
java.lang.IllegalArgumentException: Could not resolve placeholder 'spring.datasource.url' in value "${spring.datasource.url}"
```

## Causes

### Cause: Profile not activated

`application-ci.properties` defines the key but `SPRING_PROFILES_ACTIVE` is unset.

### Cause: Key renamed

The key was renamed in one file only.

## Investigation

Print the active profiles at start-up. Compare the key names across all property files.

## Fixes

Set `SPRING_PROFILES_ACTIVE=ci` for the job, or add the key to the default properties.

## Verification

The context starts in the test step.
