---
{"doc_id": "KB-CE-004", "title": "Invalid configuration value type: port is not a number", "doc_type": "guide", "categories": ["config_env"], "version": 1, "error_signatures": ["NumberFormatException: For input string", "Failed to bind properties under 'server'"], "status": "active"}
---
# Invalid configuration value type: port is not a number

## Symptoms

`java.lang.NumberFormatException: For input string: "${PORT}"` or a binding error for a numeric property.

## Causes

### Cause: Variable expanded to an empty or literal value

The shell did not expand the variable, so the literal text reaches the application.

### Cause: Quotes or spaces in the value

A trailing space in the workflow value breaks parsing.

## Fixes

Quote the value correctly in the workflow and validate numeric settings at start-up with a clear message.

## Verification

The application starts and logs the effective port.
