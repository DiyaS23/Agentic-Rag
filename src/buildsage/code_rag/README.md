# code_rag
**Responsibility.** Code-Aware RAG (independent RAG 1, Developer A): read a repository snapshot,
filter files, chunk them (Java by structure, other files by blocks or line windows), embed, index
per (repository, commit SHA) and retrieve code with citable `CodeRef`s. It never imports Knowledge
RAG code. It talks to the rest of the system only through the shared contracts (`Retriever`,
`CodeLookup`, `CodeIndexer`, `SourceProvider`, `Embedder`).
| Module | Task | Purpose |
|---|---|---|
| `sources/local.py` | 9.1 | read-only `LocalDirectorySource` (secret files and symlink escapes refused) |
| `sources/github_archive.py` | 9.2 | GitHub tarball snapshot into the source cache, then a `LocalDirectorySource` (OD-19) |
| `filtering.py`, `secrets.py` | 9.3 | file scope (recommended OD-8 scope as config data), skip reasons |
| `structure/java.py` | 9.4 | tree-sitter Java structure (types, methods, line ranges) |
| `chunking.py` | 9.5 | structural Java chunker, block chunkers, line-window fallback, registry |
| `metadata.py` | 9.7 | deterministic `chunk_id`, `CodeResultMetadata`, `CodeRef` |
| `embedding.py` | 9.8 | `build_code_embedder(Settings)`: shared Sentence Transformers adapter, own model setting |
| `index.py`, `config.py` | 9.9 | ChromaDB store, one cosine collection per snapshot, sidecar state |
| `indexer.py` | 9.9 | `CodeIndexer.ensure_index(source)` |
| `retriever.py` | 10.1, 10.2 | `CodeRetriever.retrieve` (semantic) and `lookup` (exact class, method, path, line) |
| `registration.py` | 10.3 | production registration (`discover_retrievers` finds it) |
The evaluation harness and results are in `evaluation/code_rag/`.
**Interface.** `CodeRetriever.retrieve(RetrievalQuery) -> RetrievalResponse` needs
`CodeFilters.repository` and `CodeFilters.commit_sha`. Without them the answer is
`retrieval.scope_required`. A snapshot can only read its own collection. `lookup(CodeLookupQuery,
line=None)` finds chunks by exact keys that must all match. Expected failures never raise: a
missing, incomplete or empty index, a model mismatch and an unavailable embedder come back as
`status="error"` with an `ErrorInfo`. Nothing is invented.
**Index lifecycle (Q-14).** The index is derived data, built on demand. `ensure_index(source)`
returns a complete index with the same embedding model and index version without reading the
source (`built=False`). It rebuilds a missing, `building` (crashed or failed build), corrupt or
model-mismatched snapshot (`on_model_mismatch="raise"` refuses the last case). The sidecar state is
`building` while writing and `complete` only at the end, so a partial index is never readable
(`index.incomplete`). A commit is immutable, so a snapshot is never updated in place.
**Thresholds (OD-11, pending).** `CODE_TAU_REL` and `CODE_TAU_CONF` have no default. The production
factory raises `ConfigurationError` (`config.threshold_missing`) while `CODE_TAU_REL` is unset. The
proposal (bge-small: `tau_rel` 0.70, `tau_conf` 0.76) is in `evaluation/code_rag/README.md` and
awaits approval by both developers.
**Storage and config.** `Settings.code_index_dir` (default `data/chroma/code`), separate from the
Knowledge RAG store (Settings refuse the same or nested directories). `Settings.source_cache_dir`
holds downloaded archives. `Settings.code_embedding_model` (default `BAAI/bge-small-en-v1.5`) and
`code_top_k` are shared settings. The real model needs the `knowledge-embeddings` extra and loads
lazily. Set `HF_HUB_OFFLINE=1` to forbid network access.
**Errors.** `SourceProviderError`, `EmbeddingUnavailableError`, `IndexBuildError` and
`IndexCorruptedError` (codes `index.missing`, `index.incomplete`, `index.empty`,
`index.model_mismatch`, and others) from `buildsage.common.errors`.
**Test.** `uv run pytest tests/code_rag`. Everything runs offline with `FakeEmbedder`. The
real-model check of the whole evaluation is marked `eval`. The agent tests over the real index are
in `tests/agents/code_investigation/test_agent_real_rag.py` (real model under `slow`, skipped when
the extra or the cached model is missing).
