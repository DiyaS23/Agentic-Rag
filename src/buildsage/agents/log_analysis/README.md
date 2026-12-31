# agents/log_analysis
**Responsibility.** Log Analysis Agent (Developer A, FR-11): read the processed log of one failed
job and report findings and extracted facts. Read only. It uses no RAG.
| Module | Task | Purpose |
|---|---|---|
| `prepare.py` | 14.1 | `prepare`: segment selection within a token budget, `LogFacts` extraction, deterministic findings |
| `agent.py` | 14.2 | `LogAnalysisAgent.run`: LLM draft, citation guard, merge |
| `prompts/v1.md` | 14.2 | versioned system prompt |
**Interface.** `LogAnalysisAgent(llm, framer, ...).run(AgentInput[LogAnalysisInput]) ->
AgentOutput[LogAnalysisOutput]`. It never raises and always returns a valid output.
1. `prepare` runs before any LLM call. `LogFacts` always comes from it, not from the model.
2. The LLM drafts findings into a local schema. Log text reaches the model only inside framed data
   blocks (`PromptFramer`), as data and not as instructions.
3. A deterministic guard enforces the citation whitelist (segments shown to the model), verifies
   excerpts against the segment text, may downgrade a status but never raises it, and bounds free
   text.
4. If the LLM stage fails, the output is `degraded` and keeps the deterministic facts and findings.
**Errors.** LLM failures become `degraded` with an `ErrorInfo`. Invalid input becomes `failed`.
**Test.** `uv run pytest tests/agents/log_analysis`. Everything runs offline with `FakeLLMClient`
and the `datasets/dev_a/github` fixtures.
