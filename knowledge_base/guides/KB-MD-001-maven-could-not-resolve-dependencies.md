---
{"doc_id": "KB-MD-001", "title": "Maven 'Could not resolve dependencies' failures", "doc_type": "guide", "categories": ["missing_dependency"], "version": 1, "error_signatures": ["Could not resolve dependencies for project", "Could not find artifact", "Failed to collect dependencies"], "status": "active"}
---
# Maven 'Could not resolve dependencies' failures

Maven cannot download one of the artifacts the project declares.

## Symptoms

```
[ERROR] Failed to execute goal on project pricing-service: Could not resolve dependencies for project com.acme:pricing-service:jar:1.0:
Could not find artifact com.acme:pricing-lib:jar:2.3.1 in central (https://repo.example.org/maven2)
```

## Causes

### Cause: The version does not exist

The version number in the `pom.xml` has a typo, or the version was never published.

### Cause: The artifact lives in a private repository

The repository is not declared in the `pom.xml` or in the runner's `settings.xml`.

### Cause: Stale negative cache

An earlier failed lookup is cached and Maven does not retry until the cache expires.

## Investigation

Search the repository manager for the exact group, artifact and version. Check the `repositories` and `mirrors` sections. Run the build once with `-U` to force an update.

## Fixes

Correct the version or publish the artifact. Add the repository and its credentials through the CI secret store. Use `mvn -U` once to refresh stale metadata. Do not delete the whole local repository as a first step.

## Verification

`mvn dependency:resolve` succeeds, then the full build passes.
