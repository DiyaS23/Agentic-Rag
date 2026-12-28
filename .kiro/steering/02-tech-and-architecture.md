---
inclusion: always
---

# BuildSage: Technology and Architecture Principles

## Technology Stack

| Concern | Choice |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| Agent orchestration | LangGraph |
| LLM inference | Ollama, local |
| Embeddings | Sentence Transformers, pre-trained models |
| Vector database | ChromaDB |
| Structured database | SQLite |
| Source integration | GitHub REST API |
| CI/CD | GitHub Actions |
| Testing | pytest |

Do not add technologies beyond this list without explaining why they are required and obtaining approval from both developers.

## Zero-Budget Constraints (₹0)

- No paid LLM APIs, embedding APIs, cloud infrastructure, vector databases, or subscriptions.
- No model training or fine-tuning. Use pre-trained models only.
- Use local Ollama inference and local persistence (ChromaDB, SQLite on disk).
- Prefer lightweight models that run on CPU. Do not assume a GPU.
- Design for ordinary laptops: consider memory, model size, embedding batch size, index size, and latency.
- Any proposal that could incur cost, including free tiers that need a card or can lapse into billing, requires explicit approval before use.

## Components and Responsibilities

**A. GitHub Integration**: accept repository and run identifiers; retrieve run details, jobs, and logs; identify failed jobs; handle API errors and inaccessible repositories; preserve workflow metadata.

**B. Log Processing and Failure Classification**: extract errors, stack traces, and failure messages; remove noise without losing meaningful information; classify into the five MVP categories; preserve original evidence and references; handle ambiguity.

**C. Code Investigation**: identify relevant source and test files; examine classes, functions, methods; link log errors to source locations where possible; identify relevant dependencies and relationships; provide file paths and line references when available.

**D. Code-Aware RAG** (independent RAG #1): extract source; identify code structures; create meaningful chunks; generate embeddings; index; retrieve semantically; return code context with references. Corpus: source files, classes, functions, methods, tests, snippets, paths, code metadata.

**E. Knowledge RAG** (independent RAG #2): ingest and validate documents; preprocess and chunk; embed; store in ChromaDB; retrieve; return document references and metadata. Corpus: troubleshooting docs, technical guides, synthetic incident records, known failure patterns, common causes, suggested fixes, verification procedures.

**F. Orchestration (LangGraph)**: execution order, dependencies, agent communication, failure handling.

**G. API and UI**: FastAPI exposes investigations; Streamlit presents reports.

**H. Persistence**: SQLite for structured data (runs, investigations, reports); ChromaDB for vectors.

## High-Level Architecture

```
User (Streamlit) -> FastAPI -> LangGraph workflow
                                |-- GitHub Integration -> Log Processing/Classification
                                |-- Log Analysis Agent
                                |-- Code Investigation Agent -> Code Retrieval -> Code-Aware RAG (Chroma collection: code)
                                |-- Knowledge Retrieval Agent -> Knowledge RAG (Chroma collection: knowledge)
                                |-- Fix Recommendation Agent
                                |-- Root Cause Synthesis Agent
                                -> Evidence validation -> Investigation report -> SQLite
```

This diagram shows intent only. Exact graph topology, parallelism, and state shape are decided in the architecture stage.

## Agent Roster

- **Log Analysis Agent**: understands logs, extracts error information, identifies failure indicators, outputs structured findings.
- **Code Investigation Agent**: investigates relevant application and test code, finds possible links between error and code, returns code-related evidence.
- **Code Retrieval Component**: uses Code-Aware RAG to fetch code context.
- **Knowledge Retrieval Agent**: uses Knowledge RAG to fetch troubleshooting information and incident records.
- **Fix Recommendation Agent**: analyzes evidence, suggests practical fixes, explains relevance, includes verification steps.
- **Root Cause Synthesis Agent**: combines log, code, and knowledge findings; identifies possible root causes; separates facts from hypotheses; flags conflicting or insufficient evidence.

Do not create additional agents unnecessarily. Keep responsibilities focused, with explicit input/output contracts.

## Agentic Workflow Principles

- LangGraph owns orchestration. Agents do not call each other directly.
- Agents communicate through typed state, validated by shared Pydantic schemas.
- Each node declares its inputs, outputs, and failure behavior.
- A failing node must degrade gracefully: record the failure, continue where possible, and mark the report as partial. It must not crash the investigation or invent results.
- Deterministic code (parsing, classification rules, validation) is preferred over an LLM call where it is sufficient. Use the LLM where reasoning or language generation is needed.
- LLM calls are bounded: timeouts, retry limits, and maximum context sizes.

## Two Independent RAG Systems

- Code-Aware RAG and Knowledge RAG are separate modules with separate storage (separate Chroma collections or directories), chunking, metadata schemas, and tests.
- Neither imports the other's implementation.
- They are integrated only through shared Pydantic schemas and agreed retriever interfaces.
- Each must be buildable and testable alone, using its own synthetic dataset and fixtures, and with stub or mock counterparts.

## Open Architecture Questions

Recorded in `06-open-decisions.md`. Do not decide them silently.
