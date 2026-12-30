---
{"doc_id": "KB-CB-005", "title": "Legacy Ant javac classpath errors", "doc_type": "guide", "categories": ["compilation_build"], "version": 1, "error_signatures": ["package does not exist", "build.xml:42: Compile failed"], "status": "deprecated"}
---
# Legacy Ant javac classpath errors

Deprecated: the company moved all projects from Ant to Maven.

## Symptoms

`package org.example does not exist` and `build.xml:42: Compile failed`.

## Fixes

Add the jar to the `<classpath>` element of the `javac` task in `build.xml`.

## Verification

Run `ant compile`.
