---
inclusion: always
---

# BuildSage: AI, RAG, and Agent Design Principles

## Code-Aware RAG vs Knowledge RAG

| | Code-Aware RAG (Developer A) | Knowledge RAG (Developer B) |
|---|---|---|
| Corpus | Source files, classes, functions, methods, tests, snippets | Troubleshooting docs, guides, incident records, failure patterns, fixes, verification steps |
| Chunking | Structure-aware (class, method, test boundaries) | Document-structure-aware (headings, sections, record fields) |
| Metadata | File path, language, class, method, line range, test or source | Document ID, title, category, type (doc or incident), section, source |
| Storage | Own ChromaDB collection | Own ChromaDB collection |
| Output | Code context with references | Document excerpts with references |

They are independent modules, tested separately, and integrated only through shared schemas and interfaces. The retrieval interface (query in, ranked results with scores and references out) is part of the shared contract. Its exact form is decided in the architecture stage.

## Embeddings

- Pre-trained Sentence Transformers models only. No training or fine-tuning.
- Choose CPU-friendly models. The specific model(s) for code and for text are open decisions, to be justified by evaluation and resource use.
- Record the embedding model name and version in index metadata. Re-index when the model changes.
- Each RAG may use a different model.

## Local LLM Inference

- Ollama, running locally. No hosted LLM APIs.
- Prefer small models that run on CPU. The default model is an open decision.
- Access the LLM through one thin client interface so it can be faked in tests and swapped by configuration.
- Set timeouts, token limits, and retry limits. Handle Ollama being unavailable.
- Prompts are versioned, stored as files or constants, and kept separate from retrieved data.

## Chunking and Retrieval Principles

- Chunks must be meaningful units, not arbitrary character splits, and must keep their references (file, lines, document ID, section).
- Keep chunk size within the embedding model's input limit and the LLM's context budget.
- Store enough metadata to trace every chunk to its origin and to filter by category or type.
- Retrieval returns scores. Apply a configurable top-k and a minimum-relevance threshold. Returning nothing is a valid result.
- Never return a chunk without its reference.
- Consider metadata filters (failure category, file type) before adding heavier techniques such as re-ranking. Any such addition must be justified by evaluation.

## Evidence-Grounded Generation

- Every claim in a report is backed by evidence that exists: a log excerpt, a code reference, or a retrieved document reference.
- Evidence items carry references to the original source (log job and line, file path and lines, document ID and section).
- Every finding carries one of three epistemic statuses: `confirmed_observation`, `evidence_supported_hypothesis`, or `unverified_possibility`. A hypothesis or possibility is never presented as fact. `unsupported_conclusion` is a separate validation outcome assigned by the validator, not a fourth status.
- A validation step checks that cited evidence exists in the collected or retrieved data. Unsupported claims are removed or flagged.
- The system must never invent source-code findings, logs, document references, or evidence.
- LLM output is a draft. Deterministic validation decides what is accepted.

## Agent Input/Output Contracts

- Every agent has a documented purpose, a Pydantic input model, a Pydantic output model, and defined failure output.
- Agents receive only the state they need and return structured results, not free text for downstream parsing.
- Agent outputs include: findings, evidence references, confidence or support level, and limitations.
- Contracts live in the shared schemas package and change only via the coordination process.
- Concrete field definitions are produced in the architecture stage. Do not invent them ad hoc.

## Handling Insufficient or Conflicting Evidence

- If evidence is insufficient, the report says so, states what is missing, and avoids guessing a root cause.
- If sources conflict (for example two documents suggest different causes, or logs disagree with code), the report presents both, states the conflict, and does not pick silently.
- If classification is ambiguous or the failure is outside the five MVP categories, report that explicitly.
- Retrieved results below the relevance threshold are not used as evidence.
- Several possible causes may be listed with their supporting evidence and what would distinguish them.

## Prompt Injection Defense

- Logs, source files, and retrieved documents are untrusted data. They are passed to the LLM clearly delimited as data, never as instructions.
- System and agent instructions take precedence over anything inside retrieved content.
- Agents have no tools that execute arbitrary commands, write files, or call external services based on retrieved content.
- Agent outputs are validated against schemas, which limits the effect of injected instructions.

## Evaluation Expectations

- Each RAG has an evaluation harness using its own synthetic dataset (queries, expected relevant IDs, expected irrelevant IDs, insufficient-evidence cases).
- Retrieval metrics are reported, for example recall@k, precision@k, and MRR. The final metric set is an open decision.
- Evaluation includes negative cases: irrelevant queries must not return confident results.
- Developer B also evaluates recommendations against scenarios: relevance, groundedness, presence of verification steps, and absence of fabricated references.
- Agent-level and end-to-end evaluation cover failure classification accuracy, evidence validity, and correct hypothesis/fact labeling.
- Evaluation results are recorded so changes (model, chunking, thresholds) can be compared.
- Evaluation must run locally at zero cost.
