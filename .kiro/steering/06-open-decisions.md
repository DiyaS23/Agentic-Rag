---
inclusion: always
---

# BuildSage: Open Decisions and Assistant Working Rules

## Working Rules for Kiro in This Project

- Read all steering documents at the start of each session. Do not assume knowledge beyond them.
- Work only on the current stage. Do not jump ahead (for example, do not implement code during the requirements stage).
- Do not implement application code, install packages, generate datasets, commit, push, or change branches unless explicitly asked for the current stage.
- Respect the Developer A / Developer B split. Do not place work or files in the other developer's area without being told.
- Never silently make major architectural decisions. Record missing decisions here and ask.
- Never introduce paid services. Never add technology outside the approved stack without approval.
- Explain reasoning like a mentor: both developers should learn from the work.

## Open Decisions (Require Approval)

| # | Decision | Notes |
|---|---|---|
| 1 | Python version | Pin once chosen. |
| 2 | Dependency and environment tooling (pip, uv, poetry, etc.) | The repo has a `.venv` already. |
| 3 | Formatter, linter, type checker | For example ruff and mypy. Needs approval. |
| 4 | Repository directory layout and file ownership map | Decided in the architecture stage. |
| 5 | Shared schema and retriever interface definitions | Agreed before independent implementation. |
| 6 | Ollama default model(s) | CPU-friendly, evaluated on resource use and quality. |
| 7 | Sentence Transformers model(s) for code and for text | May differ per RAG. |
| 8 | Language scope of Code-Aware RAG | The dataset is Java. Whether other languages are in scope is undecided. |
| 9 | Code parsing approach for structure identification | Parser choice must be free and local. Needs approval. |
| 10 | LangGraph topology (parallel vs sequential nodes, state shape) | Architecture stage. |
| 11 | Retrieval and evaluation metrics, plus pass thresholds | Final set to be agreed. |
| 12 | Log size limits and preprocessing strategy for very large logs | Affects context budget. |
| 13 | Report format and fields (JSON, Markdown, both) | Architecture stage. |
| 14 | SQLite schema and what is persisted | Architecture stage. |
| 15 | Lead and reviewer for each shared responsibility | Keeps contribution balanced. |
| 16 | Secret redaction approach | Design stage. |
| 17 | CI workflow scope for BuildSage's own repository | Built in a later stage. |
| 18 | Handling failures outside the five categories | Currently: report as unsupported or ambiguous. Confirm. |
| 19 | Whether investigated repository code is fetched via API only or cloned locally | Affects read-only guarantees and design. |
| 20 | Whether a real (non-synthetic) repository is used for a demo | Synthetic only is assumed for now. |
