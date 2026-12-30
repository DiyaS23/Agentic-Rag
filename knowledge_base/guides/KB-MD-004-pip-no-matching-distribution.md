---
{"doc_id": "KB-MD-004", "title": "pip 'No matching distribution found' in Python builds", "doc_type": "guide", "categories": ["missing_dependency"], "version": 1, "error_signatures": ["ERROR: No matching distribution found for", "Could not find a version that satisfies the requirement"], "status": "active"}
---
# pip 'No matching distribution found' in Python builds

The Python install step cannot find the package or version in `requirements.txt`.

## Symptoms

```
ERROR: Could not find a version that satisfies the requirement acme-utils==9.9.9 (from versions: 1.0.0, 1.1.0)
ERROR: No matching distribution found for acme-utils==9.9.9
```

## Causes

### Cause: Version typo or yanked release

The pinned version does not exist or was removed.

### Cause: Python version too old for the package

The package requires a newer Python than the runner provides.

## Fixes

Pin an existing version, or raise the Python version of the workflow.

## Verification

`pip install -r requirements.txt` completes.
