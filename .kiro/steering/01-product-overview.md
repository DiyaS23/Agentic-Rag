---
inclusion: always
---

# BuildSage: Product Overview

BuildSage is an **Agentic AI-powered CI/CD Failure Investigation System**. It connects to GitHub, collects failed GitHub Actions workflow data, analyzes logs, investigates source code, retrieves troubleshooting knowledge through two independent RAG systems, and coordinates specialized AI agents to produce an evidence-based failure investigation report.

BuildSage investigates failures. It must not simply summarize logs.

## Problem Statement

CI/CD pipelines fail often: compilation errors, unit test failures, missing dependencies, Docker build failures, and missing or wrong configuration. When a GitHub Actions run fails, developers investigate by hand. They open the run, inspect failed jobs, read or download large logs, find stack traces, read source and tests, check dependencies and configuration, and look for similar past incidents. This is slow, especially when logs are large and the cause is not obvious.

## Questions a Report Must Answer

1. What failed?
2. Where did it fail?
3. What error or failure pattern was detected?
4. Which source files or tests are relevant?
5. What could be the underlying cause?
6. What evidence supports that explanation?
7. What can be done to fix it?
8. How can the fix be verified?

## Goals

- Automate and assist CI/CD failure investigation for the MVP failure categories.
- Connect evidence across logs, source code, and troubleshooting knowledge.
- Produce reports that separate confirmed observations from hypotheses.
- Demonstrate practical Agentic AI, RAG, backend, CI/CD, and testing skills.
- Run entirely locally at a development cost of ₹0.

## Non-Goals

- Not a general-purpose DevOps platform.
- No automatic source-code modification, deployment, or rollback.
- No model training or fine-tuning.
- No failure categories beyond the five MVP categories (until explicitly approved).
- No paid services of any kind.
- No arbitrary command execution driven by log or document content.

## MVP Scope: Supported Failure Categories

1. Compilation / build failure
2. Unit test failure
3. Missing dependency
4. Docker build failure
5. Configuration / environment variable failure

Ambiguous or unsupported failures must be reported as such, not forced into a category.

## Expected System Behavior (Reference Scenario)

A Java app has an `OrderService` and a unit test `createOrder_ShouldReturnOrder`. A GitHub Actions run fails with a `NullPointerException` because the customer object is null.

1. The user provides the GitHub repository and failed workflow run.
2. BuildSage retrieves workflow run details, jobs, failed jobs, and logs.
3. The Log Analysis Agent identifies the `NullPointerException` and the relevant stack trace.
4. The Code Investigation Agent examines the related test and application source.
5. Code-Aware RAG retrieves relevant classes, methods, and snippets.
6. Knowledge RAG retrieves troubleshooting docs and similar incident records about null values and unit-test failures.
7. Agents share findings through the LangGraph workflow.
8. The system synthesizes the evidence and generates an investigation report.

The report may suggest that a missing customer initialization or mock setup is a possible cause. It must label this as a **hypothesis**, not a confirmed observation. The system must never invent source-code findings, logs, document references, or evidence.

## Development Stages (Broad Order)

1. Project steering documents
2. Detailed requirements
3. Architecture and interface design
4. Synthetic test datasets
5. Shared contracts and foundation
6. Developer A and Developer B independent implementations
7. RAG evaluation
8. Agent development and integration
9. LangGraph orchestration
10. FastAPI integration
11. Streamlit frontend
12. End-to-end testing
13. Engineering review
14. Documentation

Build incrementally. Each stage needs clear deliverables and acceptance criteria. Do not implement the whole project at once, and do not skip ahead of the current stage without approval.
