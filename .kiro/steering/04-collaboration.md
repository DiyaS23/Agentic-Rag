---
inclusion: always
---

# BuildSage: Developer Responsibilities and Collaboration

Two developers work on BuildSage. Both must contribute significantly to AI, RAG, and agentic work. Neither is limited to basic API, UI, or documentation tasks. **This split is fixed. Do not change it without both developers' explicit agreement.**

## Developer A: Pipeline Intelligence and Code-Aware RAG

Branch: `feature/dev-a-pipeline-intelligence`

1. GitHub integration
2. Workflow run collection
3. Job and log collection
4. Failure classification
5. Log preprocessing
6. Log Analysis Agent
7. Code Investigation Agent
8. Source-code extraction
9. Code structure identification
10. Code chunking
11. Code embedding generation
12. Code indexing
13. Code-aware semantic retrieval
14. Code retrieval evaluation

Developer A must be able to develop and test Code-Aware RAG without Developer B's implementation.

**Dataset (owned by A):** synthetic Java application with service, repository, and controller classes; unit tests; multiple failure scenarios; synthetic GitHub Actions logs; workflow, job, and run fixtures; source-code changes tied to failures; expected code retrieval results; relevant and irrelevant code queries; insufficient-evidence cases.

## Developer B: Knowledge RAG and Recommendation Intelligence

Branch: `feature/dev-b-knowledge-rag`

1. Troubleshooting knowledge base
2. Synthetic troubleshooting documentation
3. Synthetic previous incident records
4. Document ingestion and validation
5. Document preprocessing and chunking
6. Embedding generation
7. ChromaDB integration for knowledge retrieval
8. Semantic knowledge retrieval
9. Knowledge Retrieval Agent
10. Fix Recommendation Agent
11. Knowledge retrieval evaluation
12. Recommendation evaluation

Developer B must be able to develop and test Knowledge RAG without Developer A's implementation.

**Dataset (owned by B):** original synthetic troubleshooting Markdown docs; synthetic incident records; examples for all five categories; different causes for similar errors; overlapping and conflicting docs; incomplete and irrelevant docs; retrieval queries; expected relevant and irrelevant document IDs; insufficient-evidence cases; recommendation evaluation scenarios.

## Shared Responsibilities

- Shared Pydantic schemas and common data contracts
- LangGraph orchestration
- Multi-agent integration
- Root-cause synthesis
- Evidence validation
- Investigation report generation
- FastAPI integration
- Streamlit integration
- End-to-end testing
- AI evaluation
- Final documentation

Shared work is planned jointly. For each shared item, the architecture stage should name a lead and a reviewer so contribution stays balanced. That assignment is an open decision.

## Parallel Development Rules

1. Each developer works behind agreed interfaces and shared schemas, never against the other's implementation.
2. Each developer uses their own synthetic datasets, fixtures, and test doubles.
3. Each developer owns separate directories. No two developers edit the same file on their feature branches, except shared-contract files via the process below.
4. A developer needing something from the other's area opens an issue or discussion. They do not edit it.
5. Retriever interfaces are agreed and frozen before independent implementation starts.
6. Integration happens only after both modules pass their own tests and evaluations.
7. Avoid overlapping file ownership. Directory ownership is recorded when the layout is designed.

## Interface and Schema Coordination

- Shared schemas and interfaces are agreed **before** independent implementation.
- Shared contract files live in a single shared package. Changes require a PR reviewed and approved by both developers.
- Breaking changes need advance notice, a version bump, and a migration note.
- Contract tests verify that each module's real implementation and its stub satisfy the same interface.

## Git Workflow

- Branches: `main` (stable), `develop` (integration), plus the two feature branches above.
- Work on feature branches. Open pull requests into `develop`. **Never commit directly to `main`.**
- Do not force-push shared branches. Do not rewrite or overwrite the other developer's work.
- Every PR is reviewed by the other developer, includes tests, and passes CI before merge.
- Keep PRs small and focused. Use clear commit messages.
- Merges from `develop` to `main` happen only at agreed stable milestones.
- AI assistants (Kiro) must not change branch structure, commit, or push unless explicitly asked.
