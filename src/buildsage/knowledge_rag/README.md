# knowledge_rag

**Responsibility.** Knowledge RAG (independent RAG 2, Developer B): ingest, validate, chunk,
embed, index and retrieve troubleshooting guides and incident records. It never imports Code-Aware
RAG code. It talks to the rest of the system only through the shared contracts
(`Retriever`, `RetrievalResponse`, `Embedder`).

| Module | Task | Purpose |
|---|---|---|
| `loader.py` | 12.1 | read `knowledge_base/` (UTF-8, sorted, no network) |
| `validation.py` | 12.2 | JSON front matter, value domains, size bounds, duplicate IDs, rejection reasons |
| `chunking.py` | 12.4 | normalize Markdown, split by heading path, split long sections at paragraphs |
| `metadata.py` | 12.5 | deterministic `chunk_id`, per-category boolean keys, content hash, embedding text |
| `embedding.py` | 12.6 | Sentence Transformers adapter (CPU, lazy, `EmbeddingUnavailableError`) |
| `index.py` | 12.7 | ChromaDB cosine collection, idempotent upsert, stale deletion, no partial index |
| `ingest.py` | 12.7 | the pipeline: load, validate, chunk, embed, index, report |
| `cli.py` | 12.9 | `buildsage-ingest-knowledge` |
| `retriever.py` | 13.1 | `KnowledgeRetriever`: thresholds, filters, status, `KnowledgeRef` on every result |
| `registration.py` | | production registration (`discover_retrievers` finds it) |
| `config.py`, `models.py` | | module-private configuration and types |

The document format is in `knowledge_base/FORMAT.md`. The evaluation harness and results are in
`evaluation/knowledge_rag/`.

**Interface.** `KnowledgeRetriever.retrieve(RetrievalQuery) -> RetrievalResponse`. Missing, empty,
unfinished or mismatched indexes and an unavailable embedder come back as `status="error"` with an
`ErrorInfo`. Nothing is invented. The relevance threshold has no default (OD-11): set
`KNOWLEDGE_TAU_REL` from the evaluation.

**Storage.** Its own directory, `Settings.knowledge_index_dir`, with one collection
(`buildsage_knowledge`) and a sidecar `index_meta.json` (model, dimension, state). Settings refuse
a code store and a knowledge store that are the same or nested directories.

**Test.** `uv run pytest tests/knowledge_rag tests/datasets`. Everything runs offline with
`FakeEmbedder`. The real-model quality check is marked `eval`.
