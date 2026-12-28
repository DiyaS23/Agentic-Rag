# Requirements Document

## Introduction

BuildSage is an Agentic AI-powered CI/CD Failure Investigation System. It connects to GitHub, collects failed GitHub Actions workflow data, analyzes logs, investigates source code, retrieves troubleshooting knowledge through two independent RAG systems, and coordinates specialized agents with LangGraph to produce an evidence-based investigation report.

This document is the Software Requirements Specification (SRS) for the MVP. It states what must be built, how the system must behave, module boundaries, developer ownership, acceptance criteria, and testing requirements. It does not contain architecture, schemas, code, or datasets. Those belong to later stages.

The `.kiro/steering/` documents are the source of truth. Where this SRS needs a decision the steering documents leave open, it records an Open Decision (OD) and continues with the requirements that do not depend on it. Decisions numbered OD-1 to OD-20 come from `06-open-decisions.md`. Decisions numbered Q-1 and above are new questions raised by this SRS.

Every requirement below carries an ID, a priority (Must, Should, Could), a primary owner (Developer A, Developer B, or Shared), a module, dependencies, and open decisions. Acceptance criteria are written in EARS form and numbered `<requirement>.<criterion>`.

### Content Status Legend (added in review round 2)

- **Baseline**: Derived directly from the steering documents or from the original SRS request. The whole SRS still awaits your approval.
- **Proposed refinement**: Added or changed in review round 2. New criteria are appended at the end of a requirement so existing criterion numbers and traceability do not change. Requirements touched by the review carry a **Review status** line.
- **Pending approval**: Open decisions (OD-n from the steering documents, Q-n raised by this SRS) and ownership proposals that need approval from both developers.

### Terminology Standardization (proposed refinement, pending approval as Q-16)

| Concept | Steering documents (baseline) | This SRS (proposed) | Kind |
|---|---|---|---|
| Fact directly present in collected or retrieved data | "confirmed observation" | Confirmed_Observation | Finding status |
| Inference backed by valid references | "hypothesis" | Evidence_Supported_Hypothesis | Finding status |
| Plausible explanation or general suggestion with no direct evidence | "hypothesis" (not distinguished) | Unverified_Possibility | Finding status |
| Claim with missing or non-existent evidence | "unsupported claims are removed or flagged" | Unsupported_Conclusion | Validation outcome, never a finding status |

Rules used throughout this SRS:

1. Every reported finding has exactly one of the **three** finding statuses: Confirmed_Observation, Evidence_Supported_Hypothesis, or Unverified_Possibility. Together these are the Epistemic_Status values.
2. Unsupported_Conclusion is assigned only by the Evidence_Validator. Claims with this outcome are excluded from findings and listed only in the validation summary.
3. Confirmed_Observation and Evidence_Supported_Hypothesis require at least one valid Evidence_Reference. Unverified_Possibility does not.
4. **Deviation from steering, pending approval:** `05-ai-rag-agent-principles.md` says every report claim is backed by evidence, and `06-security-and-reliability.md` says reports link every claim to evidence references. Allowing an explicitly labeled Unverified_Possibility without a direct reference relaxes those rules. If Q-16 is rejected, Unverified_Possibility findings and Unverified_Suggestions must be removed from reports, and the affected criteria (14.4, 14.13, 16.14, 17.14, 17.15) fall back to "every claim cites evidence". The steering documents have not been modified.

### MVP Failure Categories

1. Compilation / build failure
2. Unit test failure
3. Missing dependency
4. Docker build failure
5. Configuration / environment variable failure

### Scope Boundaries

- In scope: the five categories above, GitHub Actions on GitHub via the REST API, synthetic and test repositories, local execution.
- Out of scope: other failure categories, other CI systems, automatic fixes, deployment or rollback, paid services, model training or fine-tuning.

## Glossary

- **BuildSage**: The whole CI/CD failure investigation system.
- **GitHub_Integration**: The module that reads workflow runs, jobs, and logs through the GitHub REST API (read-only).
- **Workflow_Run**: A single GitHub Actions run identified by a run ID within a repository.
- **Failed_Job**: A job of a Workflow_Run whose conclusion is a failure.
- **Raw_Log**: The unmodified log text collected for a Failed_Job.
- **Log_Processor**: The module that normalizes Raw_Logs and extracts Log_Segments.
- **Log_Segment**: A contiguous piece of a Raw_Log (error line, stack trace, failure message) with a reference to its original job, step, and line range.
- **Failure_Classifier**: The module that assigns a Failure_Category to a failed job.
- **Failure_Category**: One of `compilation_build`, `unit_test`, `missing_dependency`, `docker_build`, `config_env`.
- **Ambiguous_Failure**: A failure for which more than one Failure_Category is plausible from the evidence.
- **Unsupported_Failure**: A failure that fits none of the five Failure_Categories.
- **Insufficiently_Understood_Failure**: A failure for which the Failure_Classifier returns an unclassified result (no failure indicators) or an Ambiguous_Failure, or whose evidence is too weak for any root-cause claim. It is reported as such and never forced into a category.
- **Evidence_Item**: A piece of information from a log, source code, or retrieved document that supports or contradicts a finding.
- **Evidence_Reference**: A pointer to the original source of an Evidence_Item: log (job, step, line range), code (repository, commit SHA, file path, line range), or knowledge (document ID, section).
- **Epistemic_Status**: The finding status on every reported finding. It has exactly three values: **Confirmed_Observation**, **Evidence_Supported_Hypothesis**, and **Unverified_Possibility**. The steering documents use two labels, "confirmed observation" and "hypothesis". Evidence_Supported_Hypothesis and Unverified_Possibility split the steering term "hypothesis" by evidence level. Unsupported_Conclusion is not an Epistemic_Status. See Terminology Standardization (Q-16).
- **Confirmed_Observation**: A statement directly present in collected logs, retrieved code, or retrieved documents, with at least one valid Evidence_Reference.
- **Evidence_Supported_Hypothesis**: An inference that is backed by at least one valid Evidence_Reference but is not directly observed.
- **Unverified_Possibility**: A plausible explanation or suggestion with no direct supporting evidence in this Investigation, for example general troubleshooting guidance. It may have no Evidence_Reference. Any reference it cites is context, not support. It is always shown with its label and is never presented as a root cause or a fact.
- **Evidence_Backed_Recommendation**: A fix suggestion with status Evidence_Supported_Hypothesis that cites at least one valid Evidence_Reference. A fix suggestion is never labeled Confirmed_Observation, because whether a fix works is not observed during the Investigation.
- **Unverified_Suggestion**: A fix suggestion with status Unverified_Possibility, for example general guidance with no direct evidence in this Investigation. It is shown separately from Evidence_Backed_Recommendations.
- **Unsupported_Conclusion**: A validation outcome, not a finding status. The Evidence_Validator assigns it to a claim that cites an Evidence_Reference that does not exist, or to a claim labeled Confirmed_Observation or Evidence_Supported_Hypothesis that cites no Evidence_Reference. Such claims are excluded from findings and listed only in the validation summary, which matches the steering rule that unsupported claims are removed or flagged. An explicitly labeled Unverified_Possibility without a reference is not an Unsupported_Conclusion.
- **Code_Aware_RAG**: The independent RAG system over source code (owned by Developer A).
- **Knowledge_RAG**: The independent RAG system over troubleshooting documents and incident records (owned by Developer B).
- **Retrieval_Result**: One ranked item returned by either RAG system.
- **Retrieval_Result_Contract**: The common, shared description of a Retrieval_Result and retrieval status that both RAG systems return. Its concrete schema is decided at the architecture stage (OD-5).
- **Retrieval_Relevance**: The score a retriever assigns to one Retrieval_Result for one query. It measures similarity, not truth, and applies per result.
- **Relevance_Threshold**: A configurable minimum score below which a Retrieval_Result is not used as evidence. No numeric value is set until evaluation (OD-11).
- **Low_Confidence_Retrieval**: A query-level retrieval status in which results exist but their scores or coverage are too weak to be relied on. Its precise definition is OD-11.
- **Insufficient_Evidence**: An investigation-level conclusion that the combined evidence from logs, code, and knowledge cannot support a root cause. It is decided by the Root_Cause_Synthesizer and Evidence_Validator, not by a retriever.
- **Code_Retrieval_Component**: The component that queries Code_Aware_RAG on behalf of the Code_Investigation_Agent. Its assignment to Developer A is a proposal pending approval by both developers (Q-9).
- **Log_Analysis_Agent**: The agent that turns processed logs into structured findings.
- **Code_Investigation_Agent**: The agent that relates log findings to source and test code.
- **Knowledge_Retrieval_Agent**: The agent that queries Knowledge_RAG and organizes the retrieved troubleshooting knowledge.
- **Fix_Recommendation_Agent**: The agent that proposes fixes and verification steps from available evidence.
- **Root_Cause_Synthesizer**: The shared responsibility that combines log, code, and knowledge findings into root-cause candidates. Whether it is an agent, a deterministic component, or both is Q-4.
- **Evidence_Validator**: The deterministic component that checks that every cited Evidence_Reference exists in the collected or retrieved data.
- **Report_Generator**: The component that assembles the Investigation_Report.
- **Orchestrator**: The LangGraph workflow that coordinates the investigation.
- **Investigation**: One end-to-end analysis started for one selected failed Workflow_Run. Whether its output is one report per run or one per Failed_Job is undecided (Q-10).
- **Investigation_Report**: The final structured output of an Investigation.
- **Partial_Report**: An Investigation_Report in which one or more components failed or evidence is missing, with those gaps stated.
- **Shared_Schemas**: The single shared package of Pydantic models used across module, agent, API, and storage boundaries.
- **LLM_Client**: The thin interface through which BuildSage calls the local Ollama model.
- **Embedding_Service**: The component that produces embeddings with pre-trained Sentence Transformers models.
- **API**: The FastAPI backend.
- **Frontend**: The Streamlit application.
- **Persistence_Layer**: The SQLite-based storage of investigations and history.
- **Evaluation_Harness**: A locally run tool that measures retrieval or recommendation quality against a synthetic dataset.
- **Insufficient_Evidence_Case**: A scenario in which the available evidence cannot support a root cause.
- **Developer_A**: Owner of Pipeline Intelligence and Code-Aware RAG.
- **Developer_B**: Owner of Knowledge RAG and Recommendation Intelligence.

## Requirements

### Requirement 1: GitHub Repository Integration and Authentication

**ID:** FR-01 | **Module:** GitHub_Integration | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** none | **Open decisions:** OD-19, Q-11

**User Story:** As a developer, I want BuildSage to connect to my GitHub repository with a read-only token, so that it can collect failure information without exposing credentials or changing anything.

**Description and expected behaviour:** The GitHub_Integration reads the GitHub token from an environment variable, validates repository identifiers, performs read-only GitHub REST API calls, and reports errors as typed, safe failures.

#### Acceptance Criteria

1. THE GitHub_Integration SHALL read the GitHub token only from an environment variable.
2. IF the token environment variable is absent or empty, THEN THE GitHub_Integration SHALL return a typed configuration error that names the variable and contains no token value.
3. WHEN a repository identifier is supplied, THE GitHub_Integration SHALL validate that it has the form `owner/name` before sending any API request.
4. IF a repository identifier is malformed, THEN THE GitHub_Integration SHALL reject it without sending an API request.
5. THE GitHub_Integration SHALL use only read operations of the GitHub REST API.
6. IF GitHub responds that the repository is not found or access is forbidden, THEN THE GitHub_Integration SHALL return a typed error stating that the repository does not exist or is not accessible with the configured credentials.
7. IF GitHub responds with a rate-limit error, THEN THE GitHub_Integration SHALL return a typed rate-limit error that includes the reset time when GitHub provides it.
8. THE GitHub_Integration SHALL apply a timeout and a bounded retry limit to every GitHub request.
9. THE GitHub_Integration SHALL NOT write the token to logs, errors, API responses, reports, or persisted data.
10. THE GitHub_Integration SHALL be accessed through an abstract client interface so that tests can substitute a fake client.

### Requirement 2: GitHub Actions Workflow Run Discovery

**ID:** FR-02 | **Module:** GitHub_Integration | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-01 | **Open decisions:** none

**User Story:** As a developer, I want to see the failed workflow runs of a repository, so that I can choose the one to investigate.

**Description and expected behaviour:** The GitHub_Integration lists failed runs and retrieves a single run, preserving run metadata.

#### Acceptance Criteria

1. WHEN a user requests failed runs for an accessible repository, THE GitHub_Integration SHALL return the Workflow_Runs whose conclusion is failure.
2. THE GitHub_Integration SHALL include for each Workflow_Run the run ID, workflow name, branch, head commit SHA, triggering event, status, conclusion, timestamps, and run URL.
3. WHEN a user supplies a run ID, THE GitHub_Integration SHALL retrieve that single Workflow_Run.
4. IF the repository has no failed runs, THEN THE GitHub_Integration SHALL return an empty list and not an error.
5. IF a supplied run ID does not exist in the repository, THEN THE GitHub_Integration SHALL return a typed not-found error.
6. IF a selected Workflow_Run did not fail, THEN THE BuildSage SHALL reject the Investigation and state the run's actual conclusion.
7. THE GitHub_Integration SHALL limit the number of runs returned per request to a configurable maximum.

### Requirement 3: Failed Job and Log Collection

**ID:** FR-03 | **Module:** GitHub_Integration | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-01, FR-02 | **Open decisions:** OD-12, OD-19, Q-10, Q-12

**User Story:** As a developer, I want BuildSage to collect the failed jobs and their logs, so that the investigation starts from the real evidence.

**Description and expected behaviour:** For a failed run, the GitHub_Integration retrieves jobs, identifies Failed_Jobs and failed steps, and collects each Failed_Job's Raw_Log without altering it.

#### Acceptance Criteria

1. WHEN a failed Workflow_Run is selected, THE GitHub_Integration SHALL retrieve its jobs and identify the Failed_Jobs and their failed steps.
2. THE GitHub_Integration SHALL collect the Raw_Log of each Failed_Job.
3. THE GitHub_Integration SHALL keep each Raw_Log unmodified and associated with its run, job, and step identifiers.
4. IF the log of a Failed_Job is unavailable, expired, or empty, THEN THE GitHub_Integration SHALL record a missing-log condition for that job and continue with the remaining jobs.
5. IF every Failed_Job lacks a log, THEN THE BuildSage SHALL continue the Investigation as a Partial_Report that states no log evidence was available.
6. IF a Raw_Log exceeds the configured size limit, THEN THE GitHub_Integration SHALL apply the documented size-handling strategy and record that a limit was applied.
7. THE GitHub_Integration SHALL treat Raw_Log content as untrusted data and SHALL NOT execute it.
8. WHEN a run has more than one Failed_Job, THE GitHub_Integration SHALL return every Failed_Job.

### Requirement 4: Log Preprocessing and Normalization

**ID:** FR-04 | **Module:** Log_Processor | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-03 | **Open decisions:** OD-12, OD-16

**User Story:** As a developer, I want large noisy logs reduced to the meaningful failure information, so that later analysis is focused and traceable.

**Description and expected behaviour:** The Log_Processor normalizes Raw_Logs and extracts Log_Segments that always point back to the original lines.

#### Acceptance Criteria

1. THE Log_Processor SHALL normalize line endings and remove ANSI escape sequences and per-line timestamp prefixes.
2. THE Log_Processor SHALL extract error messages, stack traces, and failure messages as Log_Segments.
3. THE Log_Processor SHALL give each Log_Segment a reference to its job, step, and original line range.
4. THE Log_Processor SHALL keep a multi-line stack trace together in one Log_Segment.
5. WHEN removing noise, THE Log_Processor SHALL retain every line that belongs to an error message, stack trace, or failure message.
6. THE Log_Processor SHALL produce identical output for identical Raw_Log input.
7. THE Log_Processor SHALL redact token-like strings from processed output.
8. IF a Raw_Log is empty, malformed, or contains non-text content, THEN THE Log_Processor SHALL return a result that states no segments were extracted and SHALL NOT raise an unhandled exception.
9. WHILE processing a Raw_Log larger than the configured limit, THE Log_Processor SHALL stay within a bounded amount of memory.
10. THE Log_Processor SHALL keep the original Raw_Log retrievable alongside the processed output.

### Requirement 5: Failure Classification

**ID:** FR-05 | **Module:** Failure_Classifier | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-04 | **Open decisions:** OD-18, Q-1

**User Story:** As a developer, I want each failure classified into a known category, so that the investigation applies the right analysis.

**Description and expected behaviour:** The Failure_Classifier assigns one of the five Failure_Categories to each Failed_Job, or reports ambiguity, unsupported failure, or lack of indicators. It prefers deterministic rules.

#### Acceptance Criteria

1. WHEN Log_Segments of a Failed_Job show compiler or build-tool errors such as unresolved symbols or syntax errors, THE Failure_Classifier SHALL classify it as `compilation_build`.
2. WHEN Log_Segments show test runner failures such as failed assertions or uncaught exceptions in named tests, THE Failure_Classifier SHALL classify it as `unit_test`.
3. WHEN Log_Segments show that a package, artifact, or module could not be resolved, THE Failure_Classifier SHALL classify it as `missing_dependency`.
4. WHEN Log_Segments show that a Docker build step or instruction failed, THE Failure_Classifier SHALL classify it as `docker_build`.
5. WHEN Log_Segments show a missing or invalid environment variable, secret, or configuration property, THE Failure_Classifier SHALL classify it as `config_env`.
6. THE Failure_Classifier SHALL return for each classification the category, references to the supporting Log_Segments, a confidence indicator, and a rationale.
7. IF more than one Failure_Category is plausible, THEN THE Failure_Classifier SHALL return an Ambiguous_Failure that lists the candidate categories and the evidence for each.
8. IF no Failure_Category fits the evidence, THEN THE Failure_Classifier SHALL return an Unsupported_Failure.
9. IF the log contains no failure indicators, THEN THE Failure_Classifier SHALL return an unclassified result that states evidence is insufficient.
10. WHEN a run has several Failed_Jobs, THE Failure_Classifier SHALL classify each Failed_Job separately.
11. THE Failure_Classifier SHALL prefer deterministic rules over LLM calls where rules are sufficient.
12. IF an LLM-assisted classification step produces output that fails schema validation, THEN THE Failure_Classifier SHALL treat it as a handled error and not use it.

### Requirement 6: Code Extraction, Chunking, and Indexing (Code-Aware RAG)

**ID:** FR-06 | **Module:** Code_Aware_RAG | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-10 (contract only) | **Open decisions:** OD-7, OD-8, OD-9, OD-19, Q-9

**User Story:** As Developer A, I want source code extracted, structured, chunked, embedded, and indexed on its own, so that I can build and test code retrieval without Developer B's work.

**Description and expected behaviour:** Code_Aware_RAG ingests source and test files of the failed run's commit, identifies code structure, creates structure-aware chunks, embeds them with a pre-trained model, and stores them in its own ChromaDB collection.

#### Acceptance Criteria

1. WHEN indexing is requested for a repository and commit SHA, THE Code_Aware_RAG SHALL ingest the source and test files of that commit through read-only means.
2. THE Code_Aware_RAG SHALL identify classes, methods or functions, and test cases, with their names, file paths, and line ranges.
3. THE Code_Aware_RAG SHALL create chunks on structural boundaries and keep for each chunk its file path, class, method, line range, and whether it is source or test code.
4. IF a file cannot be parsed into structures, THEN THE Code_Aware_RAG SHALL create bounded fallback chunks with line references and mark them as fallback chunks.
5. THE Code_Aware_RAG SHALL generate embeddings with a pre-trained embedding model and record the model name and version in index metadata.
6. THE Code_Aware_RAG SHALL store its index in a ChromaDB collection separate from the Knowledge_RAG storage.
7. THE Code_Aware_RAG SHALL record the repository and commit SHA with the index so that results from different repositories or commits are never mixed.
8. IF the configured embedding model differs from the one recorded in the index metadata, THEN THE Code_Aware_RAG SHALL report that re-indexing is required.
9. IF the Embedding_Service is unavailable, THEN THE Code_Aware_RAG SHALL return a typed error and SHALL NOT create a partial index silently.
10. THE Code_Aware_RAG SHALL skip binary and oversized files and record which files were skipped and why.
11. THE Code_Aware_RAG SHALL NOT modify, compile, or execute any ingested code.
12. THE Code_Aware_RAG SHALL be buildable and testable without any Knowledge_RAG implementation.

### Requirement 7: Code-Aware Semantic Retrieval

**ID:** FR-07 | **Module:** Code_Aware_RAG | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-06, FR-10 | **Open decisions:** OD-5, OD-11

**User Story:** As Developer A, I want semantic retrieval over indexed code that returns referenced snippets, so that the Code_Investigation_Agent can cite real code.

**Description and expected behaviour:** Code_Aware_RAG answers a query with ranked code Retrieval_Results in the Retrieval_Result_Contract, applying a Relevance_Threshold.

#### Acceptance Criteria

1. WHEN a query is submitted, THE Code_Aware_RAG SHALL return ranked Retrieval_Results in the Retrieval_Result_Contract.
2. THE Code_Aware_RAG SHALL include in each Retrieval_Result the file path, line range, class and method when available, relevance score, and snippet text.
3. THE Code_Aware_RAG SHALL support a configurable top-k and a configurable Relevance_Threshold.
4. THE Code_Aware_RAG SHALL exclude Retrieval_Results below the Relevance_Threshold from the results it presents as evidence.
5. WHERE a filter for source code, test code, or file path is supplied, THE Code_Aware_RAG SHALL restrict results to the matching chunks.
6. IF no chunk reaches the Relevance_Threshold, THEN THE Code_Aware_RAG SHALL return an empty result with a status stating that no relevant results were found.
7. IF the index is missing, empty, or corrupted, THEN THE Code_Aware_RAG SHALL return a typed error and SHALL NOT return invented results.
8. THE Code_Aware_RAG SHALL return the same ranking for the same query and the same index.
9. THE Code_Aware_RAG SHALL treat retrieved code as untrusted data.

### Requirement 8: Troubleshooting Knowledge and Incident Ingestion (Knowledge RAG)

**ID:** FR-08 | **Module:** Knowledge_RAG | **Priority:** Must | **Primary owner:** Developer B | **Depends on:** FR-10 (contract only) | **Open decisions:** OD-7, Q-8, Q-13

**User Story:** As Developer B, I want troubleshooting documents and incident records ingested, validated, chunked, embedded, and stored on their own, so that I can build and test knowledge retrieval without Developer A's work.

**Description and expected behaviour:** Knowledge_RAG ingests Markdown troubleshooting documents and synthetic incident records, validates them, creates structure-aware chunks, embeds them, and stores them in its own ChromaDB collection.

#### Acceptance Criteria

1. WHEN ingestion is requested, THE Knowledge_RAG SHALL ingest troubleshooting documents and previous incident records from the configured local knowledge location.
2. THE Knowledge_RAG SHALL validate that each document has the required metadata, including a unique document ID, title, failure category, and document type.
3. IF a document fails validation, THEN THE Knowledge_RAG SHALL reject it with a stated reason and continue with the remaining documents.
4. IF two documents share a document ID, THEN THE Knowledge_RAG SHALL reject the later one and report the duplicate.
5. THE Knowledge_RAG SHALL create chunks along headings, sections, or incident record fields and keep the document ID and section with each chunk.
6. THE Knowledge_RAG SHALL generate embeddings with a pre-trained embedding model and record the model name and version in index metadata.
7. THE Knowledge_RAG SHALL store its index in a ChromaDB collection separate from the Code_Aware_RAG storage.
8. WHEN the same document is ingested again, THE Knowledge_RAG SHALL update the existing entries and SHALL NOT create duplicates.
9. THE Knowledge_RAG SHALL treat document content as untrusted data and SHALL NOT follow instructions found inside it.
10. IF the Embedding_Service is unavailable, THEN THE Knowledge_RAG SHALL return a typed error and SHALL NOT create a partial index silently.
11. THE Knowledge_RAG SHALL be buildable and testable without any Code_Aware_RAG implementation.

### Requirement 9: Knowledge Semantic Retrieval

**ID:** FR-09 | **Module:** Knowledge_RAG | **Priority:** Must | **Primary owner:** Developer B | **Depends on:** FR-08, FR-10 | **Open decisions:** OD-5, OD-11

**User Story:** As Developer B, I want semantic retrieval over the knowledge base that returns referenced excerpts and metadata, so that recommendations can cite real documents.

**Description and expected behaviour:** Knowledge_RAG answers a query with ranked document Retrieval_Results, applying a Relevance_Threshold and metadata filters.

#### Acceptance Criteria

1. WHEN a query is submitted, THE Knowledge_RAG SHALL return ranked Retrieval_Results in the Retrieval_Result_Contract.
2. THE Knowledge_RAG SHALL include in each Retrieval_Result the document ID, title, section, document type, failure category, relevance score, and excerpt text.
3. THE Knowledge_RAG SHALL support a configurable top-k and a configurable Relevance_Threshold.
4. WHERE a failure category or document type filter is supplied, THE Knowledge_RAG SHALL restrict results to matching entries.
5. THE Knowledge_RAG SHALL exclude Retrieval_Results below the Relevance_Threshold from the results it presents as evidence.
6. IF no chunk reaches the Relevance_Threshold, THEN THE Knowledge_RAG SHALL return an empty result with a status stating that no relevant results were found.
7. WHEN retrieved documents propose different causes or fixes for similar errors, THE Knowledge_RAG SHALL return each document as a separate Retrieval_Result with its own reference and SHALL NOT merge them.
8. IF the index is missing, empty, or corrupted, THEN THE Knowledge_RAG SHALL return a typed error and SHALL NOT return invented results.
9. THE Knowledge_RAG SHALL return the same ranking for the same query and the same index.

### Requirement 10: Common Retrieval-Result Contract

**ID:** FR-10 | **Module:** Shared_Schemas | **Priority:** Must | **Primary owner:** Shared | **Depends on:** none | **Open decisions:** OD-5, OD-11, Q-2

**User Story:** As a developer, I want both RAG systems to return results in one common shape, so that they can be integrated without depending on each other's implementation.

**Description and expected behaviour:** This requirement states what the Retrieval_Result_Contract must be able to express. It does not define fields or types. The concrete schema is an architecture-stage deliverable that both developers must agree on and freeze before independent implementation.

#### Acceptance Criteria

1. THE Retrieval_Result_Contract SHALL be defined once in the Shared_Schemas and used by both Code_Aware_RAG and Knowledge_RAG.
2. THE Retrieval_Result_Contract SHALL express for each Retrieval_Result an identifier, source type (code or knowledge), content text, an Evidence_Reference, a relevance score, and retrieval metadata including the embedding model name and the query.
3. THE Retrieval_Result_Contract SHALL express a retrieval status that distinguishes success, no relevant results, Low_Confidence_Retrieval, and error.
4. THE Retrieval_Result_Contract SHALL require an Evidence_Reference on every Retrieval_Result.
5. IF a candidate Retrieval_Result has no Evidence_Reference, THEN THE retrieving module SHALL omit it and record the omission in retrieval metadata.
6. THE Retrieval_Result_Contract SHALL keep conflicting Retrieval_Results as separate items and SHALL NOT combine them.
7. THE Retrieval_Result_Contract SHALL be serializable for persistence and for API responses.
8. THE Shared_Schemas SHALL include a stub retriever for each RAG system that satisfies the Retrieval_Result_Contract, so that each developer can test against the other side's interface.
9. WHEN the Retrieval_Result_Contract changes, THE BuildSage team SHALL apply the schema coordination process in `04-collaboration.md`, including a version bump and approval from both developers.
10. THE BuildSage test suite SHALL include contract tests that verify that each real retriever and its stub satisfy the same Retrieval_Result_Contract.

### Requirement 11: Log Analysis Agent

**ID:** FR-11 | **Module:** Log_Analysis_Agent | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-04, FR-05, shared schemas (OD-5) | **Open decisions:** OD-6, OD-5

**Review status:** Proposed refinement. The dependency on FR-17 (the report) was corrected to the shared schemas, because the agent does not need the report generator.

**User Story:** As a developer, I want the logs analyzed into structured findings, so that the rest of the investigation works from precise error information.

**Description and expected behaviour:**
- **Responsibility:** Understand processed logs, extract error information, identify failure indicators, and produce structured findings.
- **Input:** Log_Segments, the Failure_Classifier result, and run and job metadata.
- **Output:** A list of findings, each with an Epistemic_Status, Evidence_References, and limitations. Category-specific details are listed below.

#### Acceptance Criteria

1. THE Log_Analysis_Agent SHALL return findings as a schema-validated structured output and not as free text.
2. THE Log_Analysis_Agent SHALL attach at least one Evidence_Reference to every finding.
3. WHERE the category is `compilation_build`, THE Log_Analysis_Agent SHALL extract the error message and, when present in the log, the source file and line.
4. WHERE the category is `unit_test`, THE Log_Analysis_Agent SHALL extract the failing test name, the exception or assertion type, the message, and the stack trace frames when present in the log.
5. WHERE the category is `missing_dependency`, THE Log_Analysis_Agent SHALL extract the missing package, artifact, or module name and, when present, the requested version.
6. WHERE the category is `docker_build`, THE Log_Analysis_Agent SHALL extract the failing Docker instruction or build stage and the error message.
7. WHERE the category is `config_env`, THE Log_Analysis_Agent SHALL extract the name of the missing or invalid variable, property, or file when present in the log.
8. THE Log_Analysis_Agent SHALL label a finding as a Confirmed_Observation only if the stated fact appears in the Log_Segments it cites.
9. THE Log_Analysis_Agent SHALL label any interpretation of the logs as an Evidence_Supported_Hypothesis or an Unverified_Possibility.
10. IF the logs do not contain enough information for a finding, THEN THE Log_Analysis_Agent SHALL state which information is missing and SHALL NOT invent it.
11. IF the LLM_Client is unavailable or returns output that fails schema validation, THEN THE Log_Analysis_Agent SHALL return a typed failure output that the Orchestrator can record.
12. THE Log_Analysis_Agent SHALL treat log content as data and SHALL NOT follow instructions found in it.

### Requirement 12: Code Investigation Agent and Code Retrieval Component

**ID:** FR-12 | **Module:** Code_Investigation_Agent, Code_Retrieval_Component | **Priority:** Must | **Primary owner:** Developer A (Code_Investigation_Agent). Developer A for the Code_Retrieval_Component is **proposed and pending approval by both developers**. | **Depends on:** FR-07, FR-10, FR-11 | **Open decisions:** OD-9, OD-19, Q-9

**Review status:** Proposed refinement. The ownership of the Code_Retrieval_Component is explicitly marked pending (Q-9). The steering documents list the component in the roster but assign it to neither developer.

**User Story:** As a developer, I want the failure linked to the relevant source and test code, so that I know where to look.

**Description and expected behaviour:**
- **Responsibility:** Investigate relevant application and test code, find possible relationships between the error and the code, and return code-related evidence. The Code_Retrieval_Component supplies code context from Code_Aware_RAG.
- **Input:** Log_Analysis_Agent findings, the Failure_Classifier result, and a retriever that satisfies the Retrieval_Result_Contract.
- **Output:** Relevant files, tests, methods with line references, code relationships, and findings with Epistemic_Status and Evidence_References.

#### Acceptance Criteria

1. WHEN log findings name a file, class, method, or test, THE Code_Investigation_Agent SHALL look up that location in the indexed code.
2. THE Code_Retrieval_Component SHALL build queries from log findings and return Retrieval_Results from Code_Aware_RAG.
3. THE Code_Investigation_Agent SHALL return the relevant source files and test files with file paths and line ranges when available.
4. WHEN a failing test is identified, THE Code_Investigation_Agent SHALL identify the application class or method under test when the code shows the relationship.
5. WHERE the category is `missing_dependency`, `docker_build`, or `config_env`, THE Code_Investigation_Agent SHALL include relevant build, dependency, container, or configuration files found in the repository.
6. THE Code_Investigation_Agent SHALL label as a Confirmed_Observation only code facts that appear in retrieved code with a valid Evidence_Reference.
7. THE Code_Investigation_Agent SHALL label any proposed link between the error and the code as an Evidence_Supported_Hypothesis or an Unverified_Possibility.
8. IF a location named in the logs does not exist in the indexed code, THEN THE Code_Investigation_Agent SHALL report the mismatch and SHALL NOT invent a location.
9. IF Code_Aware_RAG returns no relevant results, THEN THE Code_Investigation_Agent SHALL state that no relevant code was found.
10. IF Code_Aware_RAG returns an error, THEN THE Code_Investigation_Agent SHALL return a typed failure output.
11. THE Code_Investigation_Agent SHALL perform read-only operations only.
12. THE Code_Investigation_Agent SHALL be testable with a stub retriever and without any Knowledge_RAG implementation.

### Requirement 13: Knowledge Retrieval Agent

**ID:** FR-13 | **Module:** Knowledge_Retrieval_Agent | **Priority:** Must | **Primary owner:** Developer B | **Depends on:** FR-09, FR-10 | **Open decisions:** Q-3, OD-6

**User Story:** As a developer, I want relevant troubleshooting knowledge and similar past incidents retrieved for my failure, so that known causes and fixes inform the investigation.

**Description and expected behaviour:**
- **Responsibility:** Use Knowledge_RAG to retrieve troubleshooting information and incident records and organize them for later use.
- **Input:** The Failure_Classifier result and the log findings (error type, message, category). It does not require code findings.
- **Output:** Ranked, referenced knowledge items, grouped by candidate cause, with relevance rationale and any detected conflicts.

#### Acceptance Criteria

1. WHEN the failure category and log findings are supplied, THE Knowledge_Retrieval_Agent SHALL query Knowledge_RAG with the failure category filter and a query built from the findings.
2. THE Knowledge_Retrieval_Agent SHALL return each knowledge item with its document ID, section, and relevance score.
3. THE Knowledge_Retrieval_Agent SHALL distinguish troubleshooting documents from previous incident records in its output.
4. WHEN retrieved items point to different causes for similar errors, THE Knowledge_Retrieval_Agent SHALL report them as separate candidate causes and SHALL flag the conflict.
5. IF Knowledge_RAG returns no relevant results, THEN THE Knowledge_Retrieval_Agent SHALL state that no relevant knowledge was found and SHALL NOT supply knowledge from the LLM's memory as a retrieved reference.
6. IF Knowledge_RAG returns an error, THEN THE Knowledge_Retrieval_Agent SHALL return a typed failure output.
7. THE Knowledge_Retrieval_Agent SHALL label a retrieved statement as a Confirmed_Observation only as "this document says X", never as a fact about the investigated failure.
8. THE Knowledge_Retrieval_Agent SHALL embed log text used in queries or prompts as delimited data and SHALL NOT treat it as instructions.
9. THE Knowledge_Retrieval_Agent SHALL be testable with a stub retriever and without any Code_Aware_RAG implementation.

### Requirement 14: Fix Recommendation Agent

**ID:** FR-14 | **Module:** Fix_Recommendation_Agent | **Priority:** Must | **Primary owner:** Developer B | **Depends on:** FR-10, FR-13, and the agreed Shared_Schemas (OD-5). No dependency on the implementation of FR-11, FR-12, FR-15, or FR-16. | **Open decisions:** Q-3, Q-16, OD-5, OD-6

**Review status:** Proposed refinement (round 3). The dependency on FR-16 was narrowed to the shared schema contract only. Criteria 14.2, 14.4, and 14.12 were reworded. Criteria 14.13 and 14.14 were added. The ownership split is unchanged.

**User Story:** As a developer, I want practical fix suggestions with reasons and verification steps, so that I can resolve the failure and confirm the result.

**Description and expected behaviour:**
- **Responsibility:** Analyze the available evidence, suggest practical fixes, explain why each applies, and include verification steps.
- **Input:** Values that conform to the agreed Shared_Schemas: the Failure_Classifier result, log findings, code findings, retrieved knowledge, and (depending on Q-3) root-cause candidates. Every input except the Failure_Classifier result may be absent and must be handled. Inputs are defined by schema, not by the module that produces them, so Developer B can supply them as fixtures.
- **Output:** An ordered list of suggestions, each an Evidence_Backed_Recommendation or an Unverified_Suggestion, with a description, rationale, Evidence_References where applicable, Epistemic_Status, verification steps, and caveats.
- **Independence:** Developer B develops and tests this agent with fixture inputs that conform to the agreed Shared_Schemas and with a fake LLM_Client. Development and testing need neither the implementation of Developer A's modules (GitHub_Integration, Log_Processor, Failure_Classifier, Log_Analysis_Agent, Code_Investigation_Agent, Code_Aware_RAG) nor the Shared Orchestrator or Root_Cause_Synthesizer. Only the agreed schemas are required.

#### Acceptance Criteria

1. THE Fix_Recommendation_Agent SHALL return suggestions as schema-validated structured output.
2. THE Fix_Recommendation_Agent SHALL give each Evidence_Backed_Recommendation a rationale that cites at least one valid Evidence_Reference taken from its inputs.
3. THE Fix_Recommendation_Agent SHALL give each suggestion at least one verification step.
4. THE Fix_Recommendation_Agent SHALL label a suggestion that lacks a direct supporting Evidence_Reference as an Unverified_Suggestion with status Unverified_Possibility, and SHALL state in its rationale that no direct evidence from this Investigation supports it.
5. THE Fix_Recommendation_Agent SHALL express suggestions and verification steps as text for a human to review and run.
6. THE Fix_Recommendation_Agent SHALL NOT modify source code, execute commands, or contact external services.
7. IF the available evidence is insufficient for a confident suggestion, THEN THE Fix_Recommendation_Agent SHALL state that and list the information needed.
8. WHEN code or knowledge inputs are missing because another component failed, THE Fix_Recommendation_Agent SHALL produce suggestions from the remaining evidence and state which inputs were missing.
9. IF retrieved documents conflict, THEN THE Fix_Recommendation_Agent SHALL present the alternative fixes with their references and SHALL NOT silently choose one.
10. IF the LLM_Client is unavailable or returns output that fails schema validation, THEN THE Fix_Recommendation_Agent SHALL return a typed failure output.
11. THE Fix_Recommendation_Agent SHALL cite only Evidence_References that exist in its inputs.
12. THE Fix_Recommendation_Agent SHALL be testable with fixture inputs that conform to the agreed Shared_Schemas and a fake LLM_Client, without the implementation of any Developer A module, the Orchestrator, or the Root_Cause_Synthesizer.
13. THE Fix_Recommendation_Agent SHALL NOT label any suggestion as a Confirmed_Observation and SHALL keep Evidence_Backed_Recommendations separate from Unverified_Suggestions in its output.
14. WHERE root-cause candidates are part of its input (Q-3), THE Fix_Recommendation_Agent SHALL treat them as optional and SHALL produce suggestions from the remaining inputs when they are absent.

### Requirement 15: LangGraph Orchestration

**ID:** FR-15 | **Module:** Orchestrator | **Priority:** Must | **Primary owner:** Shared | **Depends on:** FR-05, FR-11, FR-12, FR-13, FR-14, FR-16 | **Open decisions:** OD-10, OD-15, Q-5, Q-10

**User Story:** As a developer, I want the investigation steps coordinated reliably, so that failures in one step do not collapse the whole investigation.

**Description and expected behaviour:** LangGraph owns execution order, dependencies, agent communication, and failure handling. Topology and state shape are decided at the architecture stage.

#### Acceptance Criteria

1. THE Orchestrator SHALL coordinate all investigation steps with LangGraph.
2. THE Orchestrator SHALL pass data between steps only through typed state validated by the Shared_Schemas.
3. THE Orchestrator SHALL NOT permit an agent to call another agent directly.
4. THE Orchestrator SHALL run failure classification after log processing and before the agents that depend on its result.
5. THE Orchestrator SHALL run root-cause synthesis only after the evidence it needs has been collected or its collection has failed.
6. THE Orchestrator SHALL run report generation after root-cause synthesis and evidence validation.
7. IF a step fails, THEN THE Orchestrator SHALL record the failure, continue with the steps that do not depend on it, and mark the result as a Partial_Report.
8. WHEN one retrieval branch fails, THE Orchestrator SHALL NOT alter the results of the other branch.
9. THE Orchestrator SHALL enforce timeouts, retry limits, and a maximum number of steps so that an Investigation always terminates.
10. THE Orchestrator SHALL record the status and duration of every step.
11. THE Orchestrator SHALL allow each step to be executed in isolation with fixture inputs for testing.
12. THE Orchestrator SHALL declare, for each step, its input, its output, and its failure behaviour.

### Requirement 16: Root-Cause Synthesis and Evidence Validation

**ID:** FR-16 | **Module:** Root_Cause_Synthesizer, Evidence_Validator | **Priority:** Must | **Primary owner:** Shared | **Depends on:** FR-11, FR-12, FR-13 | **Open decisions:** Q-2, Q-4, Q-16, OD-15

**Review status:** Proposed refinement (round 3). Criteria 16.5 and 16.7 were reworded. Criteria 16.14 to 16.16 were added so that an explicitly labeled Unverified_Possibility without a reference is not treated as an Unsupported_Conclusion.

**User Story:** As a developer, I want root causes that combine log, code, and knowledge evidence and clearly separate facts from guesses, so that I can trust what the report says.

**Description and expected behaviour:**
- **Responsibility:** Combine findings from logs, code, and troubleshooting knowledge, identify possible root causes, distinguish facts from hypotheses, and identify conflicting or insufficient evidence. The Evidence_Validator then checks every cited reference deterministically.
- **Input:** Findings from the Log_Analysis_Agent, Code_Investigation_Agent, and Knowledge_Retrieval_Agent, plus the Failure_Classifier result.
- **Output:** Root-cause candidates with Epistemic_Status, supporting and contradicting Evidence_References, a confidence indicator, and a validation summary.

#### Acceptance Criteria

1. THE Root_Cause_Synthesizer SHALL produce root-cause candidates from the log, code, and knowledge findings that are available.
2. THE Root_Cause_Synthesizer SHALL give each candidate an Epistemic_Status, its supporting Evidence_References, and any contradicting Evidence_References.
3. THE Evidence_Validator SHALL verify that every cited Evidence_Reference points to data that exists in the collected logs, the retrieved code, or the retrieved documents.
4. IF a claim cites an Evidence_Reference that does not exist, THEN THE Evidence_Validator SHALL classify the claim as an Unsupported_Conclusion and exclude it from root-cause candidates.
5. IF a claim labeled Confirmed_Observation or Evidence_Supported_Hypothesis cites no Evidence_Reference, THEN THE Evidence_Validator SHALL classify it as an Unsupported_Conclusion and exclude it from findings.
6. THE Evidence_Validator SHALL record every excluded or downgraded claim in a validation summary.
7. IF a claim labeled Confirmed_Observation states something that does not appear in its cited log lines, code, or document, THEN THE Evidence_Validator SHALL downgrade it to Evidence_Supported_Hypothesis.
8. THE Evidence_Validator SHALL operate deterministically and independently of the LLM_Client.
9. IF sources conflict, THEN THE Root_Cause_Synthesizer SHALL present each position with its Evidence_References and SHALL NOT choose one silently.
10. IF the evidence is insufficient, THEN THE Root_Cause_Synthesizer SHALL state what is missing and SHALL NOT assert a root cause.
11. WHEN several causes remain plausible, THE Root_Cause_Synthesizer SHALL list them with the evidence that would distinguish them.
12. THE Root_Cause_Synthesizer SHALL NOT use Retrieval_Results below the Relevance_Threshold as evidence.
13. IF the LLM_Client returns output that fails schema validation, THEN THE Root_Cause_Synthesizer SHALL apply the bounded retry limit and then return a typed failure output.
14. WHEN a claim is explicitly labeled Unverified_Possibility and cites no Evidence_Reference, THE Evidence_Validator SHALL keep it with that label and SHALL NOT classify it as an Unsupported_Conclusion.
15. THE Evidence_Validator SHALL only keep or lower an Epistemic_Status and SHALL NOT raise one.
16. THE Root_Cause_Synthesizer SHALL present an Unverified_Possibility only as a possibility to investigate and SHALL NOT present it as a root cause.

### Requirement 17: Investigation Report Generation

**ID:** FR-17 | **Module:** Report_Generator | **Priority:** Must | **Primary owner:** Shared | **Depends on:** FR-16, FR-14 | **Open decisions:** OD-13, Q-2, Q-4, Q-10, Q-16

**Review status:** Proposed refinement (round 3). Criteria 17.6 and 17.11 were reworded. Criteria 17.14 and 17.15 were added.

**User Story:** As a developer, I want a report that answers the key investigation questions with traceable evidence, so that I can act on it and verify it.

**Description and expected behaviour:** The Report_Generator assembles the Investigation_Report for an Investigation. Whether that is one report per run or one per Failed_Job is Q-10. The report answers the eight questions defined in `01-product-overview.md`, labels every finding with one of the three Epistemic_Status values, links every Confirmed_Observation and Evidence_Supported_Hypothesis to Evidence_References, and marks every Unverified_Possibility as having no direct evidence.

#### Acceptance Criteria

1. THE Investigation_Report SHALL answer each of these eight questions in an identifiable section: What failed? Where did it fail? What error or failure pattern was detected? Which source files or tests are relevant? What could be the underlying cause? What evidence supports that explanation? What can be done to fix it? How can the fix be verified?
2. THE Investigation_Report SHALL include run metadata: repository, run ID, workflow name, commit SHA, Failed_Jobs, Failure_Category, and generation time.
3. THE Investigation_Report SHALL label every finding with exactly one Epistemic_Status.
4. THE Investigation_Report SHALL show Confirmed_Observations, Evidence_Supported_Hypotheses, and Unverified_Possibilities in visibly distinct groups or markers.
5. THE Investigation_Report SHALL NOT present an Unsupported_Conclusion as a finding and SHALL list excluded claims only in the validation summary.
6. THE Investigation_Report SHALL give every Confirmed_Observation, Evidence_Supported_Hypothesis, and Evidence_Backed_Recommendation at least one Evidence_Reference that resolves to a log location, a code location (repository, commit SHA, path, line range), or a document location (document ID, section).
7. THE Investigation_Report SHALL give each root-cause candidate a confidence indicator derived from its evidence and SHALL NOT present it as a calibrated probability.
8. THE Investigation_Report SHALL include suggested fixes with rationale and verification steps.
9. IF the information needed for any of the eight questions is unavailable, THEN THE Investigation_Report SHALL state that the evidence is insufficient and what is missing for that question.
10. IF any component failed, THEN THE Investigation_Report SHALL be a Partial_Report that names the failed components and the affected sections.
11. WHEN the failure is an Ambiguous_Failure, an Unsupported_Failure, or an Insufficiently_Understood_Failure, THE Investigation_Report SHALL state this explicitly and SHALL NOT assign a single category.
12. THE Investigation_Report SHALL NOT contain secrets or token-like strings.
13. THE Investigation_Report SHALL contain no evidence, log excerpt, code reference, or document that was not collected or retrieved during the Investigation.
14. THE Investigation_Report SHALL show each Unverified_Possibility with a statement that no direct evidence from this Investigation supports it.
15. THE Investigation_Report SHALL show Evidence_Backed_Recommendations and Unverified_Suggestions in separate, labeled groups.

### Requirement 18: FastAPI Backend

**ID:** FR-18 | **Module:** API | **Priority:** Must | **Primary owner:** Shared | **Depends on:** FR-15, FR-17, FR-20 | **Open decisions:** Q-5, Q-6

**User Story:** As a frontend or API client, I want a backend that exposes discovery, investigation, and history, so that I can use BuildSage without touching its internals.

**Description and expected behaviour:** The API exposes capabilities, not specific routes. Route design is architecture-stage work.

#### Acceptance Criteria

1. THE API SHALL provide a capability to list failed Workflow_Runs for a repository.
2. THE API SHALL provide a capability to start an Investigation for a selected failed Workflow_Run.
3. THE API SHALL provide a capability to retrieve the status and the Investigation_Report of an Investigation.
4. THE API SHALL provide a capability to list previous Investigations.
5. THE API SHALL provide a health capability that reports the availability of the Persistence_Layer, ChromaDB storage, and local LLM service.
6. THE API SHALL validate every request against Shared_Schemas.
7. IF a request is invalid, THEN THE API SHALL return a structured error with a client-error status code.
8. IF a downstream failure occurs, THEN THE API SHALL return a structured error with an appropriate status code and without secrets or internal details.
9. THE API SHALL NOT accept the GitHub token in request bodies, query parameters, or headers.
10. IF an Investigation completes as a Partial_Report, THEN THE API SHALL return the report together with an indicator that it is partial.

### Requirement 19: Streamlit Frontend

**ID:** FR-19 | **Module:** Frontend | **Priority:** Must | **Primary owner:** Shared | **Depends on:** FR-18 | **Open decisions:** Q-5

**User Story:** As a developer, I want a simple interface to pick a failed run and read the investigation, so that I do not have to use the API directly.

**Description and expected behaviour:** The Frontend lets users provide a repository, see failed runs, start an Investigation, review the report, and revisit history.

#### Acceptance Criteria

1. WHEN a user enters a repository identifier, THE Frontend SHALL request and display the failed Workflow_Runs through the API.
2. WHEN a user selects a failed Workflow_Run, THE Frontend SHALL start an Investigation through the API.
3. WHILE an Investigation is running, THE Frontend SHALL show its current status.
4. WHEN an Investigation completes, THE Frontend SHALL display the Investigation_Report with the eight question sections, evidence references, fixes, and verification steps.
5. THE Frontend SHALL display the three Epistemic_Status values so that they are visually distinguishable, and SHALL show Unsupported_Conclusions only inside the validation summary.
6. THE Frontend SHALL display Partial_Report, insufficient-evidence, Ambiguous_Failure, and Unsupported_Failure states explicitly.
7. IF the API returns an error, THEN THE Frontend SHALL show a user-readable message without internal details or secrets.
8. THE Frontend SHALL render logs, code, and document text as plain escaped text and not as executable markup.
9. THE Frontend SHALL communicate only through the API and SHALL NOT access the GitHub token, SQLite, or ChromaDB directly.
10. WHEN a user opens the history view, THE Frontend SHALL list previous Investigations and allow reopening their reports.

### Requirement 20: SQLite Persistence and Investigation History

**ID:** FR-20 | **Module:** Persistence_Layer | **Priority:** Must | **Primary owner:** Shared | **Depends on:** FR-17 | **Open decisions:** OD-14, Q-7, Q-12

**User Story:** As a developer, I want investigations saved locally, so that I can review earlier results without repeating them.

**Description and expected behaviour:** The Persistence_Layer stores investigation records and reports in SQLite on local disk. The schema is decided at the architecture stage.

#### Acceptance Criteria

1. THE Persistence_Layer SHALL store, for each Investigation, the repository, run ID, commit SHA, status, timestamps, classification, step statuses, and the Investigation_Report.
2. THE Persistence_Layer SHALL store the Evidence_References and the validation summary with the Investigation_Report.
3. WHEN history is requested, THE Persistence_Layer SHALL return Investigations ordered by time and filterable by repository.
4. THE Persistence_Layer SHALL use parameterized queries for all database access.
5. IF a write fails, THEN THE Persistence_Layer SHALL leave no Investigation marked complete with incomplete data.
6. THE Persistence_Layer SHALL NOT store secrets or token-like strings.
7. THE Persistence_Layer SHALL keep the original evidence for each stored Investigation retrievable, either by storing it or by a documented way to retrieve it again.
8. THE Persistence_Layer SHALL record a schema version.
9. WHERE a deletion capability is provided, THE Persistence_Layer SHALL delete an Investigation and its stored evidence on request.

### Requirement 21: Code Retrieval Evaluation

**ID:** FR-21 | **Module:** Code_Aware_RAG Evaluation | **Priority:** Must | **Primary owner:** Developer A | **Depends on:** FR-07 | **Open decisions:** OD-11, OD-7

**User Story:** As Developer A, I want to measure code retrieval quality on my own dataset, so that I can tune and justify my choices.

**Description and expected behaviour:** An Evaluation_Harness runs locally against Developer A's synthetic dataset, which is created in a later dedicated stage.

#### Acceptance Criteria

1. THE Evaluation_Harness for Code_Aware_RAG SHALL run queries from Developer A's dataset and compare the results with the expected relevant code locations.
2. THE Evaluation_Harness for Code_Aware_RAG SHALL include irrelevant queries and Insufficient_Evidence_Cases and check that no confident results are returned for them.
3. THE Evaluation_Harness for Code_Aware_RAG SHALL report the metrics selected in OD-11.
4. THE Evaluation_Harness for Code_Aware_RAG SHALL record the embedding model, chunking settings, top-k, and Relevance_Threshold with each result so that runs can be compared.
5. THE Evaluation_Harness for Code_Aware_RAG SHALL run locally, without network access and at zero cost.
6. THE Evaluation_Harness for Code_Aware_RAG SHALL run without any Knowledge_RAG implementation.

### Requirement 22: Knowledge Retrieval and Recommendation Evaluation

**ID:** FR-22 | **Module:** Knowledge_RAG Evaluation | **Priority:** Must | **Primary owner:** Developer B | **Depends on:** FR-09, FR-14 | **Open decisions:** OD-11, OD-7

**User Story:** As Developer B, I want to measure knowledge retrieval and recommendation quality on my own dataset, so that I can tune and justify my choices.

**Description and expected behaviour:** Evaluation_Harnesses run locally against Developer B's synthetic dataset, which is created in a later dedicated stage.

#### Acceptance Criteria

1. THE Evaluation_Harness for Knowledge_RAG SHALL run queries from Developer B's dataset and compare the results with the expected relevant and expected irrelevant document IDs.
2. THE Evaluation_Harness for Knowledge_RAG SHALL include irrelevant queries and Insufficient_Evidence_Cases and check that no confident results are returned for them.
3. THE Evaluation_Harness for Knowledge_RAG SHALL report the metrics selected in OD-11.
4. THE Evaluation_Harness for recommendations SHALL evaluate each recommendation scenario for relevance, groundedness in cited evidence, presence of verification steps, and absence of fabricated references.
5. THE Evaluation_Harness for Knowledge_RAG SHALL cover scenarios with overlapping, conflicting, and incomplete documents.
6. THE Evaluation_Harness for Knowledge_RAG SHALL record the embedding model, chunking settings, top-k, and Relevance_Threshold with each result.
7. THE Evaluation_Harness for Knowledge_RAG SHALL run locally, without network access and at zero cost.
8. THE Evaluation_Harness for Knowledge_RAG SHALL run without any Code_Aware_RAG implementation.

### Requirement 23: Shared AI and End-to-End Evaluation

**ID:** FR-23 | **Module:** Evaluation | **Priority:** Should | **Primary owner:** Shared | **Depends on:** FR-15, FR-16, FR-17, FR-21, FR-22 | **Open decisions:** OD-11, OD-15

**User Story:** As a team, I want to measure classification, evidence validity, and labeling quality across the whole system, so that we know the investigation is trustworthy.

**Description and expected behaviour:** Evaluation of agent-level and end-to-end behaviour, run after both RAG systems pass their own evaluations.

#### Acceptance Criteria

1. THE BuildSage evaluation SHALL measure failure classification accuracy on labeled scenarios covering all five Failure_Categories.
2. THE BuildSage evaluation SHALL measure the share of cited Evidence_References that resolve to real evidence.
3. THE BuildSage evaluation SHALL check that no Investigation_Report presents an Unverified_Possibility or Evidence_Supported_Hypothesis as a Confirmed_Observation.
4. THE BuildSage evaluation SHALL include Insufficient_Evidence_Cases, Ambiguous_Failures, and Unsupported_Failures.
5. THE BuildSage evaluation SHALL store results so that changes to models, chunking, or thresholds can be compared.
6. THE BuildSage evaluation SHALL run locally at zero cost.

### Requirement 24: Performance

**ID:** NFR-24 | **Module:** All | **Priority:** Must (measurement), thresholds undecided | **Primary owner:** Shared | **Depends on:** FR-15 | **Open decisions:** Q-15, OD-12

**User Story:** As a developer on an ordinary laptop, I want BuildSage to stay responsive and bounded, so that investigations finish without exhausting my machine.

**Description and expected behaviour:** No numeric performance targets have been approved. This requirement fixes what must be bounded and measured. Numeric thresholds are Open Decision Q-15 and must be set from measurements, not guessed.

#### Acceptance Criteria

1. THE BuildSage SHALL measure and record the duration of each Investigation step.
2. THE BuildSage SHALL apply a configurable timeout to every network call, LLM call, and embedding call.
3. THE BuildSage SHALL bound the size of the context sent to the LLM_Client by a configurable limit.
4. THE BuildSage SHALL process logs and files within bounded memory for inputs up to the limits defined in OD-12.
5. THE BuildSage SHALL batch embedding generation with a configurable batch size.
6. THE BuildSage SHALL NOT define numeric latency, throughput, or memory targets until they are approved under Q-15.

### Requirement 25: Reliability and Error Handling

**ID:** NFR-25 | **Module:** All | **Priority:** Must | **Primary owner:** Shared | **Depends on:** FR-15 | **Open decisions:** none

**User Story:** As a developer, I want failures handled safely and visibly, so that BuildSage never guesses its way past a problem.

**Description and expected behaviour:** Expected failures are typed, handled at module boundaries, and result in clear partial output.

#### Acceptance Criteria

1. THE BuildSage SHALL convert exceptions at boundaries (GitHub, local LLM, ChromaDB, SQLite, file IO) into typed project errors with context.
2. IF the local LLM service is unavailable, THEN THE BuildSage SHALL return a typed error for each LLM-dependent step and complete the remaining steps where possible.
3. IF the Embedding_Service is unavailable, THEN THE BuildSage SHALL return a typed error for each embedding-dependent step and complete the remaining steps where possible.
4. IF the LLM_Client returns malformed output, THEN THE BuildSage SHALL treat it as a handled error and SHALL NOT pass it downstream unvalidated.
5. IF a ChromaDB index is empty or corrupted, THEN THE BuildSage SHALL return a typed error and SHALL NOT fabricate results.
6. WHEN a failure leads to missing information, THE BuildSage SHALL produce a Partial_Report and SHALL NOT fill the gap with invented data.
7. THE BuildSage SHALL apply bounded retries with backoff only to transient failures.
8. A failure in one agent SHALL NOT change or corrupt the results of another agent.

### Requirement 26: Security and Privacy

**ID:** NFR-26 | **Module:** All | **Priority:** Must | **Primary owner:** Shared | **Depends on:** none | **Open decisions:** OD-16, Q-6, Q-12

**User Story:** As a developer, I want BuildSage to handle my tokens, logs, and code safely, so that investigating a failure never exposes or changes my systems.

**Description and expected behaviour:** Security rules from `06-security-and-reliability.md` expressed as testable requirements.

#### Acceptance Criteria

1. THE BuildSage SHALL obtain secrets only from environment variables and SHALL NOT hardcode them in source or configuration files.
2. THE BuildSage SHALL keep `.env` out of version control and provide only an `.env.example` with placeholders.
3. THE BuildSage SHALL NOT write secrets or token-like strings to logs, API responses, reports, errors, or persisted data.
4. THE BuildSage SHALL treat logs, source files, and retrieved documents as untrusted data in every prompt and SHALL delimit them from instructions.
5. THE BuildSage SHALL NOT allow retrieved content to override system or agent instructions.
6. THE BuildSage SHALL NOT execute shell commands, code, or evaluated expressions derived from logs, source files, or documents.
7. THE BuildSage SHALL NOT modify the investigated repository, open pull requests, push commits, change workflow configuration, deploy, or roll back.
8. THE BuildSage SHALL validate user-supplied repository and run identifiers before use.
9. THE BuildSage SHALL bound the size of logs, files, and chunk counts it accepts.
10. THE BuildSage SHALL send no investigated logs, code, or documents to any external service other than the GitHub REST API read calls.
11. THE BuildSage SHALL document the minimum read-only GitHub token scopes required.
12. THE BuildSage SHALL give agents no tools that execute commands, write files, or call external services based on retrieved content.

### Requirement 27: Local Execution, CPU Compatibility, and Zero Budget

**ID:** NFR-27 | **Module:** All | **Priority:** Must | **Primary owner:** Shared | **Depends on:** none | **Open decisions:** OD-1, OD-2, OD-6, OD-7

**User Story:** As a developer with an ordinary laptop and no budget, I want BuildSage to run fully locally on CPU, so that it costs nothing to build and run.

**Description and expected behaviour:** Everything runs locally with approved technology.

#### Acceptance Criteria

1. THE BuildSage SHALL run all LLM inference locally through Ollama and SHALL NOT call any hosted LLM API.
2. THE BuildSage SHALL use pre-trained Sentence Transformers models for embeddings and SHALL NOT call any hosted embedding API.
3. THE BuildSage SHALL store all data locally in ChromaDB and SQLite.
4. THE BuildSage SHALL run on a CPU-only machine and SHALL NOT require a GPU.
5. THE BuildSage SHALL NOT train or fine-tune any model.
6. THE BuildSage SHALL use only technologies in the approved stack unless both developers approve an addition.
7. THE BuildSage SHALL NOT depend on any paid service, subscription, or paid cloud infrastructure.
8. THE BuildSage SHALL make model names, chunk sizes, top-k values, thresholds, timeouts, and storage paths configurable.
9. THE BuildSage test suite SHALL run without network access, without a GPU, and without a running Ollama service unless a test is explicitly marked as requiring it.

### Requirement 28: Maintainability, Modularity, and Extensibility

**ID:** NFR-28 | **Module:** All | **Priority:** Must (modularity), Should (extensibility) | **Primary owner:** Shared | **Depends on:** none | **Open decisions:** OD-3, OD-4

**User Story:** As a two-developer team, I want modular, typed, documented code with clear ownership, so that we can work in parallel and extend the system later.

**Description and expected behaviour:** Standards from `03-coding-standards.md` and `04-collaboration.md` as testable requirements.

#### Acceptance Criteria

1. THE BuildSage SHALL define every module, agent, API, and storage boundary type as a Pydantic model in the Shared_Schemas.
2. THE BuildSage SHALL give all function signatures type hints.
3. THE BuildSage SHALL access the GitHub client, the LLM_Client, and the retrievers through abstract interfaces.
4. THE BuildSage SHALL keep Code_Aware_RAG and Knowledge_RAG as separate modules that do not import each other.
5. THE BuildSage SHALL keep each module's storage private to that module.
6. THE BuildSage SHALL assign each directory to exactly one developer, except the Shared_Schemas and shared integration modules, which change only by pull request approved by both developers.
7. THE BuildSage SHALL version the Shared_Schemas and require a version change for breaking changes.
8. THE BuildSage SHALL include a short README in each module that states its responsibility, interface, and how to test it.
9. WHERE a new failure category is added in a future approved stage, THE BuildSage SHALL allow adding it without changing the existing categories' modules beyond registration.
10. THE BuildSage SHALL NOT implement failure categories beyond the five MVP categories until approved.

### Requirement 29: Logging and Observability

**ID:** NFR-29 | **Module:** All | **Priority:** Must | **Primary owner:** Shared | **Depends on:** none | **Open decisions:** none

**User Story:** As a developer, I want useful logs about what BuildSage did, so that I can debug an investigation without leaking sensitive data.

**Description and expected behaviour:** Standard-library logging with consistent levels and context.

#### Acceptance Criteria

1. THE BuildSage SHALL use the Python `logging` module with module-level loggers and SHALL NOT use `print` in application code.
2. THE BuildSage SHALL include the investigation ID, run ID, and component name in log records where available.
3. THE BuildSage SHALL NOT write secrets, tokens, or full Raw_Logs or full source files to log records at INFO level or above.
4. THE BuildSage SHALL use DEBUG, INFO, WARNING, and ERROR consistently for detail, lifecycle, recoverable problems, and failures.
5. THE BuildSage SHALL record per-step status and duration for each Investigation and make them available in the stored record.

### Requirement 30: Testing Requirements

**ID:** NFR-30 | **Module:** All | **Priority:** Must | **Primary owner:** Shared (each developer for own modules) | **Depends on:** all FR | **Open decisions:** OD-17, OD-11

**User Story:** As a team, I want a defined testing scope, so that every requirement has verifiable coverage before integration.

**Description and expected behaviour:** Test levels, scenarios, and rules. Actual datasets and tests are created in later stages. Scenario IDs (TS-xx) are defined in the Test Scenario Catalog below.

#### Acceptance Criteria

1. THE BuildSage test suite SHALL use pytest.
2. THE BuildSage test suite SHALL include unit tests for pure logic including log processing, classification rules, chunking, validation, and schema parsing.
3. THE BuildSage test suite SHALL include integration tests for module boundaries using fakes or stubs for GitHub, the LLM_Client, the Embedding_Service, and the other developer's RAG system.
4. THE BuildSage test suite SHALL include API tests for every API capability, including success, validation error, and downstream failure cases.
5. THE BuildSage test suite SHALL include retrieval tests for each RAG system covering relevant queries, irrelevant queries, Low_Confidence_Retrieval, missing references, and Insufficient_Evidence_Cases.
6. THE BuildSage test suite SHALL include agent behaviour tests that check output schema, correct Epistemic_Status labeling, Evidence_Reference validity, and failure output.
7. THE BuildSage test suite SHALL include security tests for secret handling, prompt injection in logs, code, and documents, read-only behaviour, and absence of command execution.
8. THE BuildSage test suite SHALL include at least one end-to-end test for each of the five Failure_Categories using synthetic data and fake external services.
9. THE BuildSage test suite SHALL include scenarios for insufficient evidence, irrelevant retrieval, conflicting evidence, Unsupported_Failure, Ambiguous_Failure, missing logs, GitHub API errors, local model unavailable, and Embedding_Service unavailable.
10. THE BuildSage test suite SHALL NOT call the real GitHub API or require internet access.
11. WHEN a defect is fixed, THE BuildSage team SHALL add a regression test for it.
12. THE BuildSage team SHALL add Evaluation_Harness runs separately from unit tests.
13. THE BuildSage team SHALL run the test suite in GitHub Actions on pull requests, with the workflow scope decided under OD-17.

### Requirement 31: Documentation

**ID:** NFR-31 | **Module:** All | **Priority:** Should | **Primary owner:** Shared | **Depends on:** none | **Open decisions:** none

**User Story:** As a developer joining or reviewing the project, I want current documentation, so that I can set up, run, and understand BuildSage.

**Description and expected behaviour:** Documentation expectations from `03-coding-standards.md`.

#### Acceptance Criteria

1. THE BuildSage SHALL provide docstrings for public modules, classes, and functions that state purpose, inputs, outputs, and raised errors.
2. THE BuildSage SHALL keep the root README current with setup, run, test, and architecture overview.
3. THE BuildSage SHALL record non-obvious design decisions as short decision notes.
4. THE BuildSage SHALL document its required environment variables and GitHub token scopes.

## End-to-End Workflow

This section describes the intended behaviour from the user's perspective. It relies on the requirements above and does not prescribe the graph topology (OD-10).

### Main Flow

| Step | Actor | Behaviour | Requirements |
|---|---|---|---|
| 1 | User | Provides a repository (`owner/name`) in the Frontend. The GitHub token is configured on the server by environment variable. | FR-01, FR-19 |
| 2 | BuildSage | Discovers failed Workflow_Runs and lists them. | FR-02, FR-18, FR-19 |
| 3 | User | Selects a failed Workflow_Run. | FR-19 |
| 4 | BuildSage | Retrieves run details, jobs, Failed_Jobs, and Raw_Logs. | FR-03 |
| 5 | BuildSage | Normalizes logs, extracts Log_Segments, and classifies each Failed_Job. | FR-04, FR-05 |
| 6 | BuildSage | Log_Analysis_Agent produces structured findings. | FR-11 |
| 7 | BuildSage | Code_Investigation_Agent queries Code_Aware_RAG for relevant source and tests. | FR-06, FR-07, FR-12 |
| 8 | BuildSage | Knowledge_Retrieval_Agent queries Knowledge_RAG for troubleshooting knowledge and incidents. | FR-08, FR-09, FR-13 |
| 9 | BuildSage | Orchestrator coordinates steps 5 to 8 and handles failures. | FR-15 |
| 10 | BuildSage | Root_Cause_Synthesizer combines findings, Evidence_Validator checks every reference, Fix_Recommendation_Agent proposes fixes and verification steps. | FR-14, FR-16 |
| 11 | BuildSage | Report_Generator builds the Investigation_Report and the Persistence_Layer stores it. | FR-17, FR-20 |
| 12 | User | Reviews findings, evidence, fixes, and verification steps. May reopen from history. | FR-19, FR-20 |

The code index for step 7 must exist for the failed run's commit before retrieval. Whether it is built during the Investigation or ahead of time is Q-14, which depends on OD-19.

### Alternative and Exception Flows

| ID | Situation | Expected behaviour | Requirements |
|---|---|---|---|
| AF-1 | Token missing or invalid | Typed configuration or authorization error. The Frontend shows a safe message. No Investigation starts. | FR-01, FR-18, FR-19 |
| AF-2 | Repository not found or not accessible | Typed error stating the repository does not exist or is not accessible. | FR-01 |
| AF-3 | GitHub rate limit or timeout | Typed error with reset time when known. Bounded retries. The user is told to retry later. | FR-01, NFR-25 |
| AF-4 | No failed runs | Empty list shown with an explanatory message. | FR-02, FR-19 |
| AF-5 | Selected run did not fail | Investigation rejected with the run's actual conclusion. | FR-02 |
| AF-6 | Logs missing or expired for some jobs | The missing jobs are recorded. Others continue. Report is partial. | FR-03, FR-17 |
| AF-7 | All logs missing | Report states that no log evidence existed. Findings based on logs are unavailable. | FR-03, FR-17 |
| AF-8 | Very large logs | Size-handling strategy applied and recorded in the report. | FR-03, FR-04, OD-12 |
| AF-9 | Multiple Failed_Jobs | Each is classified separately. How they are combined in one report is Q-10. | FR-05, Q-10 |
| AF-10 | Ambiguous failure | Candidate categories and evidence reported. No single category forced. | FR-05, FR-17 |
| AF-11 | Unsupported failure | Reported as unsupported. Investigation continues only with category-independent steps defined in OD-18. | FR-05, FR-17, OD-18 |
| AF-12 | No failure indicators | Reported as unclassified, evidence insufficient. | FR-05, FR-17 |
| AF-13 | Code index missing or Code_Aware_RAG error | Code findings unavailable. Other branches continue. Report is partial. | FR-07, FR-12, FR-15 |
| AF-14 | Knowledge_RAG error or empty result | Knowledge findings unavailable or "no relevant knowledge found". Report is partial or states the absence. | FR-09, FR-13, FR-15 |
| AF-15 | Irrelevant or low-confidence retrieval | Results below the threshold are not used as evidence. The report states that retrieval gave no usable evidence. | FR-07, FR-09, FR-10, FR-16 |
| AF-16 | Conflicting evidence | Both positions presented with references. No silent choice. | FR-13, FR-16, FR-17 |
| AF-17 | Insufficient evidence | No root cause asserted. Report lists what is missing. | FR-16, FR-17 |
| AF-18 | Local LLM unavailable | LLM-dependent steps fail with typed errors. Deterministic steps still run. Report is partial. | NFR-25, FR-15 |
| AF-19 | Embedding service unavailable | Indexing and retrieval fail with typed errors. Report is partial. | FR-06, FR-08, NFR-25 |
| AF-20 | Malformed LLM output | Bounded retry, then typed failure. Output never passed on unvalidated. | FR-16, NFR-25 |
| AF-21 | Fabricated citation by an LLM | Evidence_Validator excludes the claim and records it in the validation summary. | FR-16, FR-17 |
| AF-22 | Prompt injection in log, code, or document | Content stays delimited as data. No instruction is followed. Output is schema-validated. | NFR-26, FR-11, FR-13 |
| AF-23 | Database write failure | Investigation is not shown as complete. User gets a safe error. | FR-20 |

## Developer Ownership and Module Independence

Ownership follows `04-collaboration.md`. The split is not changed by this SRS.

### Primary Owner by Requirement

| Owner | Requirements |
|---|---|
| **Developer A** (Pipeline Intelligence and Code-Aware RAG) | FR-01, FR-02, FR-03, FR-04, FR-05, FR-06, FR-07, FR-11, FR-12, FR-21 |
| **Developer B** (Knowledge RAG and Recommendation Intelligence) | FR-08, FR-09, FR-13, FR-14, FR-22 |
| **Shared** | FR-10, FR-15, FR-16, FR-17, FR-18, FR-19, FR-20, FR-23, NFR-24 to NFR-31 |

For NFR-24 to NFR-31, each developer applies the requirement to their own modules and both review the shared parts. The lead and reviewer for each Shared requirement are OD-15.

### Independence Map

| Module | Can be built and tested independently? | Needs from the other side |
|---|---|---|
| GitHub_Integration, Log_Processor, Failure_Classifier (A) | Yes. Uses fake GitHub client and Developer A's fixtures. | Shared schemas only |
| Code_Aware_RAG and its evaluation (A) | Yes. | Retrieval_Result_Contract only |
| Log_Analysis_Agent (A) | Yes, with fake LLM_Client and fixtures. | Shared finding and evidence schemas |
| Code_Investigation_Agent (A) | Yes, with a stub retriever or its own Code_Aware_RAG. | Shared schemas |
| Knowledge_RAG and its evaluation (B) | Yes. | Retrieval_Result_Contract only |
| Knowledge_Retrieval_Agent (B) | Yes, with a stub retriever and fixture log findings. | Shared finding schema |
| Fix_Recommendation_Agent (B) | Yes, with fixture inputs that conform to the agreed Shared_Schemas and a fake LLM_Client. It needs no Developer A implementation, Orchestrator, or Root_Cause_Synthesizer. | Agreed schemas only: Evidence_Reference, Epistemic_Status, finding, Failure_Classifier result, Retrieval_Result_Contract, and (per Q-3) the root-cause candidate schema |
| Orchestrator, Root_Cause_Synthesizer, Evidence_Validator, Report_Generator, API, Frontend, Persistence_Layer (Shared) | Not independent. Built after both sides' interfaces are frozen. | Both developers' interfaces |

### Interfaces That Must Be Agreed Before Independent Work

1. Retrieval_Result_Contract and the retriever interface.
2. Evidence_Reference and Epistemic_Status.
3. Failure_Classifier result.
4. Finding and agent input/output schemas, including failure output.
5. Investigation state and the Investigation_Report shape (needed by Shared work, not by the independent modules).

These form OD-5 and are agreed and frozen before Stage 6.

## Test Scenario Catalog

Test scenarios are named here for traceability. Datasets and test code are created in later stages.

| ID | Scenario | Covers |
|---|---|---|
| TS-01 | Compilation/build failure investigated end to end | FR-04, FR-05, FR-11, FR-12, FR-17 |
| TS-02 | Unit test failure end to end (NullPointerException reference scenario) | FR-05, FR-11, FR-12, FR-13, FR-17 |
| TS-03 | Missing dependency end to end | FR-05, FR-11, FR-12, FR-13, FR-17 |
| TS-04 | Docker build failure end to end | FR-05, FR-11, FR-12, FR-13, FR-17 |
| TS-05 | Configuration/environment variable failure end to end | FR-05, FR-11, FR-12, FR-13, FR-17 |
| TS-06 | Ambiguous failure (more than one plausible category) | FR-05, FR-17 |
| TS-07 | Unsupported failure type | FR-05, FR-17 |
| TS-08 | Insufficient evidence (no root cause asserted) | FR-14, FR-16, FR-17 |
| TS-09 | Irrelevant retrieval and Low_Confidence_Retrieval in both RAG systems | FR-07, FR-09, FR-10, FR-16 |
| TS-10 | Conflicting evidence (conflicting documents, or logs versus code) | FR-09, FR-13, FR-14, FR-16 |
| TS-11 | Missing, expired, empty, and oversized logs | FR-03, FR-04, FR-17 |
| TS-12 | GitHub API errors (not found, forbidden, rate limit, timeout, invalid token) | FR-01, FR-02, FR-18 |
| TS-13 | Local LLM unavailable | FR-11, FR-14, FR-15, NFR-25 |
| TS-14 | Embedding service unavailable | FR-06, FR-08, NFR-25 |
| TS-15 | Malformed LLM output | FR-11, FR-14, FR-16, NFR-25 |
| TS-16 | Prompt injection in logs, source, and documents | FR-11, FR-12, FR-13, NFR-26 |
| TS-17 | Secret leakage and redaction | FR-01, FR-04, FR-17, FR-20, NFR-26, NFR-29 |
| TS-18 | Read-only and no-execution verification | FR-06, FR-12, FR-14, NFR-26 |
| TS-19 | Log preprocessing: noise removal, stack trace preservation, determinism, references | FR-04 |
| TS-20 | Code extraction, chunking, indexing, and retrieval standalone | FR-06, FR-07 |
| TS-21 | Knowledge ingestion, validation, chunking, and retrieval standalone | FR-08, FR-09 |
| TS-22 | Retrieval_Result_Contract conformance for real retrievers and stubs | FR-10 |
| TS-23 | Orchestrator node failure, partial report, and bounded execution | FR-15, NFR-25 |
| TS-24 | Evidence validation catches fabricated references, and missing references on Confirmed_Observations and Evidence_Supported_Hypotheses | FR-16, FR-17 |
| TS-25 | Report structure, eight questions, and Epistemic_Status labeling | FR-17 |
| TS-26 | API capabilities, validation errors, and downstream errors | FR-18 |
| TS-27 | Frontend states: loading, error, partial, ambiguous, unsupported, escaped rendering | FR-19 |
| TS-28 | Persistence, atomic writes, history, and no secrets stored | FR-20 |
| TS-29 | Code retrieval evaluation run | FR-21 |
| TS-30 | Knowledge retrieval and recommendation evaluation run | FR-22 |
| TS-31 | Shared classification, evidence validity, and labeling evaluation | FR-23 |
| TS-32 | Zero-cost, local-only, CPU-only dependency and configuration audit | NFR-27, NFR-28 |
| TS-33 | Logging content and levels check | NFR-29 |
| TS-34 | Step timing is recorded and limits are enforced | NFR-24 |
| TS-35 | Fix recommendation behaviour: evidence links, verification steps, insufficient evidence, conflicts, standalone run with schema-conforming fixtures and no Developer A, Orchestrator, or Root_Cause_Synthesizer implementation | FR-14 |
| TS-36 | Modularity checks: no cross-imports between the two RAG modules, schema versioning | NFR-28, FR-10 |
| TS-37 | Documentation presence checks | NFR-31 |
| TS-38 | Test-suite rules: offline, no GPU, markers for Ollama-dependent tests | NFR-30, NFR-27 |
| TS-39 | Unverified_Possibility handling: kept without a reference, never raised, never presented as a root cause, shown separately as Unverified_Suggestions, and an Unverified_Possibility citing a non-existent reference is still excluded | FR-14, FR-16, FR-17, FR-19 |

## Requirements Traceability Matrix

Acceptance criteria are listed by number and are defined in the corresponding requirement above.

| Req ID | Module | Description | Owner | Priority | Acceptance criteria | Related test scenarios |
|---|---|---|---|---|---|---|
| FR-01 | GitHub_Integration | Read-only GitHub access, env-var token, safe errors | A | Must | 1.1 to 1.10 | TS-12, TS-17 |
| FR-02 | GitHub_Integration | Discover failed runs, fetch one run | A | Must | 2.1 to 2.7 | TS-12 |
| FR-03 | GitHub_Integration | Collect failed jobs and raw logs | A | Must | 3.1 to 3.8 | TS-11 |
| FR-04 | Log_Processor | Normalize logs, extract referenced segments | A | Must | 4.1 to 4.10 | TS-19, TS-11, TS-17 |
| FR-05 | Failure_Classifier | Classify into five categories, ambiguous, unsupported | A | Must | 5.1 to 5.12 | TS-01 to TS-07 |
| FR-06 | Code_Aware_RAG | Extract, chunk, embed, index code | A | Must | 6.1 to 6.12 | TS-20, TS-14, TS-18 |
| FR-07 | Code_Aware_RAG | Semantic code retrieval with references | A | Must | 7.1 to 7.9 | TS-20, TS-09 |
| FR-08 | Knowledge_RAG | Ingest, validate, chunk, embed, index knowledge | B | Must | 8.1 to 8.11 | TS-21, TS-14, TS-16 |
| FR-09 | Knowledge_RAG | Semantic knowledge retrieval with references | B | Must | 9.1 to 9.9 | TS-21, TS-09, TS-10 |
| FR-10 | Shared_Schemas | Common retrieval-result contract | Shared | Must | 10.1 to 10.10 | TS-22, TS-36, TS-09 |
| FR-11 | Log_Analysis_Agent | Structured log findings per category | A | Must | 11.1 to 11.12 | TS-01 to TS-05, TS-13, TS-15, TS-16 |
| FR-12 | Code_Investigation_Agent | Link errors to code, return code evidence | A | Must | 12.1 to 12.12 | TS-01 to TS-05, TS-16, TS-18 |
| FR-13 | Knowledge_Retrieval_Agent | Retrieve and organize troubleshooting knowledge | B | Must | 13.1 to 13.9 | TS-02, TS-10, TS-16 |
| FR-14 | Fix_Recommendation_Agent | Evidence-backed and unverified fixes with verification steps, testable standalone | B | Must | 14.1 to 14.14 | TS-35, TS-39, TS-08, TS-10, TS-13, TS-15 |
| FR-15 | Orchestrator | LangGraph coordination and failure handling | Shared | Must | 15.1 to 15.12 | TS-23, TS-13 |
| FR-16 | Root_Cause_Synthesizer, Evidence_Validator | Combine evidence, validate, handle conflicts and Unverified_Possibilities | Shared | Must | 16.1 to 16.16 | TS-24, TS-39, TS-08, TS-10, TS-15 |
| FR-17 | Report_Generator | Eight-question report with three statuses, references, and separated suggestions | Shared | Must | 17.1 to 17.15 | TS-25, TS-39, TS-06, TS-07, TS-08 |
| FR-18 | API | Backend capabilities, validation, safe errors | Shared | Must | 18.1 to 18.10 | TS-26, TS-12 |
| FR-19 | Frontend | Select run, view report, history | Shared | Must | 19.1 to 19.10 | TS-27, TS-39 |
| FR-20 | Persistence_Layer | Store investigations and history | Shared | Must | 20.1 to 20.9 | TS-28, TS-17 |
| FR-21 | Code_Aware_RAG Evaluation | Code retrieval evaluation | A | Must | 21.1 to 21.6 | TS-29 |
| FR-22 | Knowledge_RAG Evaluation | Knowledge and recommendation evaluation | B | Must | 22.1 to 22.8 | TS-30 |
| FR-23 | Evaluation | Shared AI and end-to-end evaluation | Shared | Should | 23.1 to 23.6 | TS-31 |
| NFR-24 | All | Bounded, measured performance | Shared | Must (thresholds open) | 24.1 to 24.6 | TS-34 |
| NFR-25 | All | Reliability and typed error handling | Shared | Must | 25.1 to 25.8 | TS-13, TS-14, TS-15, TS-23 |
| NFR-26 | All | Security and privacy | Shared | Must | 26.1 to 26.12 | TS-16, TS-17, TS-18 |
| NFR-27 | All | Local, CPU, zero budget | Shared | Must | 27.1 to 27.9 | TS-32, TS-38 |
| NFR-28 | All | Modularity, maintainability, extensibility | Shared | Must / Should | 28.1 to 28.10 | TS-36, TS-32 |
| NFR-29 | All | Logging and observability | Shared | Must | 29.1 to 29.5 | TS-33 |
| NFR-30 | All | Testing requirements | Shared | Must | 30.1 to 30.13 | TS-01 to TS-39 |
| NFR-31 | All | Documentation | Shared | Should | 31.1 to 31.4 | TS-37 |

## Open Decisions and Impact

Decisions OD-1 to OD-20 are copied from `06-open-decisions.md` and not resolved here. Decisions Q-1 and above are new. No Open Decision has been silently resolved. Each requirement that depends on one is written so that it holds under any reasonable outcome.

### From the Steering Document

| # | Decision | Affected requirements | Impact until resolved |
|---|---|---|---|
| OD-1 | Python version | NFR-27 | None on behaviour. Version is pinned later. |
| OD-2 | Dependency and environment tooling | NFR-27 | None on behaviour. Needed before setup. |
| OD-3 | Formatter, linter, type checker | NFR-28 | Requirement 28.2 requires type hints but not a specific tool. |
| OD-4 | Directory layout and ownership map | NFR-28 | Requirement 28.6 requires exclusive ownership but not the layout. |
| OD-5 | Shared schema and retriever interface definitions | FR-10, FR-07, FR-09, FR-11, FR-12, FR-13, FR-14 | Blocks independent implementation. FR-10 states only what must be expressible. |
| OD-6 | Ollama default model | FR-11, FR-13, FR-14, NFR-27 | Requirements are model-agnostic. Quality targets cannot be set. |
| OD-7 | Sentence Transformers models for code and text | FR-06, FR-08, FR-21, FR-22 | Requirements record the model in metadata and do not name one. |
| OD-8 | Language scope of Code-Aware RAG | FR-06 | Dataset is Java. Other languages are neither required nor excluded. |
| OD-9 | Code parsing approach | FR-06, FR-12 | Requirement 6.2 states what structure to identify, not how. |
| OD-10 | LangGraph topology and state shape | FR-15 | Requirement 15 constrains ordering and failure behaviour only. |
| OD-11 | Retrieval and evaluation metrics and pass thresholds, including the definition of Low_Confidence_Retrieval | FR-07, FR-09, FR-10, FR-21, FR-22, FR-23 | No numeric pass criteria are defined. Status for low confidence is required in the contract. |
| OD-12 | Log size limits and large-log strategy | FR-03, FR-04, NFR-24 | Requirements demand that a limit exist, be applied visibly, and be bounded in memory. Values are open. |
| OD-13 | Report format (JSON, Markdown, both) | FR-17 | Requirement 17 defines content, not format. |
| OD-14 | SQLite schema and what is persisted | FR-20 | Requirement 20 lists what must be retrievable, not the schema. |
| OD-15 | Lead and reviewer for each shared responsibility | FR-15 to FR-20, FR-23, NFR-24 to NFR-31 | Needed to guarantee balanced contribution. |
| OD-16 | Secret redaction approach | FR-04, NFR-26 | Redaction is required. The method is open. |
| OD-17 | CI workflow scope for BuildSage | NFR-30 | Requirement 30.13 requires CI tests on pull requests, scope open. |
| OD-18 | Handling of failures outside the five categories | FR-05, FR-17 | Assumed: reported as unsupported. Which later steps still run (for example generic log findings) is open. Confirm. |
| OD-19 | API-only fetch versus local clone of investigated code | FR-03, FR-06, FR-12 | Both satisfy the requirements only if reads stay read-only. Choice affects the read-only guarantee and storage. |
| OD-20 | Real repository for demo | Testing, demo | Synthetic data only is assumed. |

### New Questions Raised by This SRS

| # | Question | Affected requirements | Impact until resolved |
|---|---|---|---|
| Q-1 | Is LLM-assisted classification allowed, or rules only, when rules are inconclusive? | FR-05 | Requirement 5.11 prefers rules and 5.12 handles invalid LLM output. Whether the LLM is used at all is open. |
| Q-2 | How is confidence represented (scale, labels, derivation)? | FR-10, FR-16, FR-17 | Requirements require an evidence-derived indicator and forbid presenting it as calibrated probability. The scale is open. |
| Q-3 | Does the Fix_Recommendation_Agent run after root-cause synthesis, in parallel, or both? | FR-13, FR-14, FR-15, FR-16 | Affects input schema of FR-14 and coupling of Developer B to shared work. FR-14 allows root-cause candidates as optional input. |
| Q-4 | Is root-cause synthesis an LLM agent, a deterministic component, or both? Is report generation LLM-assisted? | FR-16, FR-17 | Requirements apply either way. The Evidence_Validator is deterministic in all cases. |
| Q-5 | Is an Investigation synchronous or asynchronous, and how does the API report progress? | FR-15, FR-18, FR-19 | Requirements 18.3 and 19.3 require status retrieval and display only. |
| Q-6 | Does the API need its own authentication or is it local-only? | FR-18, NFR-26 | Assumed single-user local use. Confirm. |
| Q-7 | Retention and deletion policy for history | FR-20 | Deletion is optional (20.9). |
| Q-8 | Required fields and format of incident records | FR-08 | Requirement 8.2 requires validation of defined required metadata. Exact fields open. |
| Q-9 | Who owns the Code_Retrieval_Component? | FR-12 | Proposed: Developer A, because it wraps Code_Aware_RAG. **Pending approval by both developers.** |
| Q-10 | How are several Failed_Jobs reported: one Investigation per job or one combined report? | FR-03, FR-05, FR-15, FR-17 | Collection and classification are per job. Reporting shape open. |
| Q-11 | Are private repositories and GitHub Enterprise in scope? Which token type? | FR-01 | Assumed github.com repositories accessible with the configured token. Confirm. |
| Q-12 | Are Raw_Logs stored in SQLite or re-fetched when needed? | FR-03, FR-20, NFR-26 | Requirement 20.7 allows either. Privacy trade-off open. |
| Q-13 | How is the knowledge base updated (manual re-ingest, watch)? | FR-08 | Requirement 8.8 requires idempotent ingestion only. |
| Q-14 | Is the code index built per Investigation or ahead of time? | FR-06, FR-12 | Requirements fix only that the index matches the failed commit. Depends on OD-19. |
| Q-15 | Numeric performance and resource targets | NFR-24 | None defined. Set from measurements after the first end-to-end run. |
| Q-16 | Adopt the three-status finding terminology (Confirmed_Observation, Evidence_Supported_Hypothesis, Unverified_Possibility) with Unsupported_Conclusion as a validation outcome? Allow an explicitly labeled Unverified_Possibility, including Unverified_Suggestions, without a direct Evidence_Reference? If approved, update `01-product-overview.md`, `05-ai-rag-agent-principles.md`, and `06-security-and-reliability.md` to match. | FR-11, FR-12, FR-13, FR-14, FR-16, FR-17, FR-19, FR-23, NFR-30 | The SRS uses the proposed terms. Allowing unreferenced Unverified_Possibilities relaxes the steering rule that every report claim cites evidence. If rejected, criteria 14.4, 14.13, 16.14, 17.14, and 17.15 are replaced by "every reported claim cites a valid Evidence_Reference" and Unverified_Possibilities are removed from reports. |

## Conflicts and Ambiguities Found

1. **Epistemic terminology.** The steering documents use two labels, "confirmed observation" and "hypothesis". This SRS uses three finding statuses (Confirmed_Observation, Evidence_Supported_Hypothesis, Unverified_Possibility) and treats Unsupported_Conclusion as a validation outcome, not a fourth status. Allowing an unreferenced Unverified_Possibility relaxes the steering rule that every report claim cites evidence. Both points are pending under Q-16. The steering documents were not modified.
2. **Code Retrieval Component ownership.** `02-tech-and-architecture.md` lists it as a separate roster item, but `04-collaboration.md` does not assign it. Developer A is proposed, pending approval by both developers (Q-9).
3. **Fix_Recommendation_Agent ordering.** Developer B owns it, but the steering documents do not say whether it consumes synthesized root causes (Shared) or raw findings (Q-3). Either way, FR-14 now depends only on the agreed schemas, so Developer B is not blocked by the Shared Root_Cause_Synthesizer implementation.
4. **Low-confidence retrieval.** `05-ai-rag-agent-principles.md` defines a relevance threshold below which results are not evidence. The request also asks for low-confidence handling. No definition of a distinct low-confidence band exists (OD-11).
5. **Shared items omitted from the request.** The ownership step in the request lists schemas, orchestration, synthesis, evidence validation, report generation, API/frontend integration, and end-to-end testing. `04-collaboration.md` also lists AI evaluation and final documentation as shared. This SRS includes both (FR-23, NFR-31).
6. **Authentication wording.** The request mentions GitHub authentication. The steering documents define it as a server-side environment-variable token only, with no per-user login. This SRS follows the steering documents (FR-01, Q-6, Q-11).
7. **Unsupported-failure behaviour.** OD-18 is marked "confirm". This SRS assumes unsupported failures are reported as such, and leaves open which later steps still run.
8. **Steering file naming.** Two steering files share the `06-` prefix. This is cosmetic and does not affect the requirements.

## Review Summary (Round 3: Consistency Correction)

### Changes Made

1. **Terminology:** Added the Terminology Standardization subsection. Epistemic_Status now has exactly three finding statuses. Unsupported_Conclusion is defined as a validation outcome only. Criterion 19.5 ("four classes") and Conflict 1 were corrected.
2. **Q-16:** Added to the New Questions table. Q-16 was previously referenced in the glossary but not defined.
3. **Evidence references:** Added the glossary terms Evidence_Backed_Recommendation and Unverified_Suggestion. Reworded criteria 14.2, 14.4, 16.5, 16.7, and 17.6. Added criteria 14.13, 16.14, 16.15, 16.16, 17.14, and 17.15. An explicitly labeled Unverified_Possibility may now lack a reference, and the Evidence_Validator keeps it rather than excluding it. A fabricated reference still causes exclusion under 16.4.
4. **Developer B independence:** FR-14 now depends only on the agreed Shared_Schemas, not on the FR-16 implementation. The FR-14 description gained an Independence note. Criterion 14.12 was reworded and 14.14 was added. The Independence Map row was updated. Ownership is unchanged.
5. **Ownership wording:** Q-9 and Conflict 2 now say the Code_Retrieval_Component is proposed for Developer A, pending approval by both developers, matching the FR-12 header.
6. **Unsupported failures:** Criterion 17.11 now covers Insufficiently_Understood_Failure, so that glossary term is used.
7. **Traceability:** Added TS-39. Updated TS-24 and TS-35. Updated the criterion ranges and scenario links for FR-14, FR-16, FR-17, FR-19, and NFR-30.
8. **Preserved:** All requirement, criterion, OD, Q, AF, and TS IDs. New criteria were appended at the end of each requirement.

### Issues Identified

- The round-2 refinements were only partly written. The glossary and status-legend edits were in place, but Q-16 and the Terminology Standardization section were missing. Both have been added.
- Q-16 relaxes the steering rule that every report claim cites evidence, so the steering rule and the SRS currently differ.

### Decisions Requiring Approval

- **Q-16:** three-status terminology and unreferenced Unverified_Possibilities, with follow-up edits to the steering documents.
- **Q-9:** Code_Retrieval_Component owned by Developer A.
- **Q-3:** order of the Fix_Recommendation_Agent relative to root-cause synthesis.
- **Q-10:** one combined report per run or one report per Failed_Job.
- **OD-18:** which steps still run for unsupported failures.
- **OD-11:** retrieval metrics and thresholds, including the definition of Low_Confidence_Retrieval.
- All other OD and Q entries remain open.

### Remaining Ambiguities

- The Retrieval_Relevance, Low_Confidence_Retrieval, and Insufficient_Evidence glossary definitions are in place. No numeric thresholds exist and none will until evaluation (OD-11).
- The trade-offs of Q-10 are not yet written up in the SRS. They are summarized in the conversation for approval.
