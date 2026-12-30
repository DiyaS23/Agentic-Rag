---
{"doc_id": "KB-CB-002", "title": "Fixing Java release mismatches in Maven builds", "doc_type": "guide", "categories": ["compilation_build"], "version": 1, "error_signatures": ["invalid target release: 21", "release version 21 not supported", "Fatal error compiling"], "status": "active"}
---
# Fixing Java release mismatches in Maven builds

The build requests a Java release that the JDK on the runner cannot compile for.

## Symptoms

```
[ERROR] Failed to execute goal maven-compiler-plugin:3.11.0:compile
[ERROR] Fatal error compiling: error: release version 21 not supported
```

## Causes

### Cause: The runner uses an older JDK

The workflow installs JDK 17 while the project sets `maven.compiler.release` to 21.

### Cause: Toolchain mismatch

A Maven toolchain points at a different JDK from the one on PATH.

## Investigation

Compare `maven.compiler.release` in the `pom.xml` with the `java-version` of the setup step in the workflow file. Print `java -version` and `mvn -version` in the log.

## Fixes

Align the JDK in the workflow with the release the project targets. Keep the project's release unchanged unless the team decides to change the supported Java version.

## Verification

The compile step passes and `mvn -version` shows the expected JDK.
