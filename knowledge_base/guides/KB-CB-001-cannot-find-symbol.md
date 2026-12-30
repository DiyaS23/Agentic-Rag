---
{"doc_id": "KB-CB-001", "title": "Resolving 'cannot find symbol' compilation errors", "doc_type": "guide", "categories": ["compilation_build"], "version": 1, "error_signatures": ["error: cannot find symbol", "COMPILATION ERROR", "symbol: method"], "status": "active"}
---
# Resolving 'cannot find symbol' compilation errors

The Java compiler stops the build because a name in the source does not resolve.

## Symptoms

```
[ERROR] COMPILATION ERROR :
[ERROR] /src/main/java/com/acme/order/OrderMapper.java:[31,24] cannot find symbol
  symbol:   method getCustomerName()
  location: variable order of type com.acme.order.Order
```

## Causes

### Cause: A rename or removal in another class

A method, field or class was renamed in one commit and the caller was not updated.

### Cause: Missing import

The class exists but its package is not imported.

### Cause: Wrong source set or module

The symbol lives in a module that this module does not depend on.

## Investigation

Open the file and line from the error. Search the repository for the symbol name and check its current spelling and package. Check the module dependencies in the build file.

## Fixes

Update the caller to the new name, add the import, or add the missing module dependency.

## Verification

Run the compile step locally (`mvn -q compile`) and then the full build.
