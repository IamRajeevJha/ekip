# Enterprise RAG Platform Requirements

This document records the agreed functional scope for Modules 1–3. The application remains a FastAPI modular monolith with PostgreSQL metadata and local file storage. Modules should expose service interfaces so later providers can be changed without rewriting API workflows.

## Module 1: Document Management

Module 1 provides a versioned REST API for document upload, validation, checksum-based duplicate detection, local file storage, metadata, pagination and filtering, version history, original-file download, updates, and deletion.

Supported extensions are configured through `SUPPORTED_EXTENSIONS`. The default set includes PDF, DOCX, TXT, Markdown, HTML, CSV, JSON, XLSX, XLS, Java, Python, JavaScript, and SQL. Upload size is controlled by `MAX_UPLOAD_SIZE`; duplicate handling is controlled by `DUPLICATE_POLICY`.

Module 1 owns document and version lifecycle. It does not own text extraction, OCR, chunking, embeddings, or vector retrieval; those responsibilities belong to later modules.

## Module 2: Document Parsing and Chunking

### Requirements

- Read the current stored document version and extract text from PDF, Word DOCX, and supported UTF-8 text/source formats.
- Return a clear processing error for corrupt, unsupported, or textless files. OCR for scanned/image-only PDFs and legacy binary `.doc` files are out of scope unless added later.
- Provide a preview API for callers that already have extracted text and a stored-document API that performs extraction before chunking.
- Support runtime selection of `auto`, fixed-size, word-count, sentence, paragraph, recursive, Markdown-aware, code-aware, and lexical-similarity strategies.
- Select a useful strategy automatically from document file type/name, while allowing per-document defaults in `custom_metadata.chunking` and request-level overrides for a single run.
- Keep strategy implementations behind a registration interface so new chunking algorithms do not require edits to the service dispatch code.
- Return chunks in source order with the selected strategy, chunk count, content, source offsets where available, and strategy metadata.
- Validate size, overlap, and strategy settings and return actionable client errors for invalid configuration.
- Do not persist chunk rows in Module 2. Module 3 owns durable chunk and embedding records.

### Acceptance criteria

1. A stored PDF, DOCX, or supported UTF-8 text file can be parsed and chunked through the API.
2. A caller can preview chunks from supplied text without storing a document.
3. Automatic selection, saved document settings, and per-request overrides behave deterministically.
4. Every built-in strategy and custom strategy registration has automated coverage.
5. Extraction failures, invalid chunk settings, and empty extracted text return clear errors.

## Module 3: Local Embeddings and Vector Indexing

### Requirements

- Persist chunks and their source document/version relationship so indexing can be retried and retrieval results can cite the source document and chunk.
- Generate embeddings locally by default using an Ollama-compatible local embedding server. The provider and model must be configurable; application logic must not depend directly on Ollama-specific response types.
- Keep an `EmbeddingProvider` interface so an in-process local Sentence Transformers adapter or another approved provider can be added without changing indexing and search workflows.
- Make model name/path, local service URL, batch size, timeout, and runtime options configurable. Do not require a cloud embedding API or send document text to a cloud provider by default.
- Provide a laptop setup guide that installs/starts the local runtime, pulls or loads the configured model, configures the application, and verifies the model endpoint and embedding dimensions.
- Provide an opt-in local integration test that uses the real local model and actual PDF/DOCX sample content through extraction, chunking, embedding, persistence, and search; verify relevant results and record the provider/model, dimensions, and elapsed time.
- Record the embedding provider, model identifier/revision when available, vector dimensions, and indexing configuration with each indexed set.
- Use the same embedding model and compatible query/document encoding for indexing and query embeddings. A model change must create a distinct index generation or trigger a complete re-embedding; vectors of incompatible dimensions must never be mixed in one searchable index.
- Store vectors in PostgreSQL using pgvector and perform cosine-similarity search with document/version and metadata filters. Keep the storage and similarity-query logic behind a repository/provider boundary.
- Make indexing idempotent for a document version and configuration. A new document version must be indexed separately; deleting a document must remove its chunks and vectors.
- Report indexing status, timestamps, and actionable failures. Start with synchronous processing suitable for a laptop; keep the service boundary ready for a future worker without introducing a broker in this module.
- Provide an API to index/reindex a document, inspect index status, remove its index, and search indexed chunks with a configurable result limit and metadata filters.
- Expose an index-inspection view with chunk text, offsets, selected strategy metadata, embedding model/dimensions, and a limited vector preview; record extraction, chunking, and embedding durations.
- Return a per-question RAG trace describing query embedding, vector-match scores/threshold, context source chunks, generation model, tokens, and stage timings. The UI must render these stages for users and administrators.
- Keep embeddings and large model artifacts out of Git. CI must test provider behavior with a fake provider and must not download a model or require Ollama to be running.

### Acceptance criteria

1. A user can index a stored document version end to end: extraction, chunking, local embedding, and vector persistence.
2. Ollama URL and embedding model can be changed through configuration without code changes.
3. Provider/model/dimension metadata is available for each indexed generation.
4. Repeating an indexing request does not create duplicate chunk/vector rows.
5. Updating or deleting a document keeps its index consistent with its document versions and lifecycle.
6. Search embeds the query with the configured compatible model and returns ranked chunks with document and version provenance.
7. Unit and API tests run in GitHub Actions without a local model download or live Ollama service.
8. A documented local validation run succeeds with a real configured model and non-mocked document content, and confirms that search returns the expected relevant sample chunk.
9. Module 3 is not considered complete until that local run has actually been performed and its model/configuration and results are recorded as implementation evidence.
10. A local chat model answers from retrieved source chunks, adds citations, and reports prompt/completion token usage; it avoids answering when no relevant content is retrieved.
11. Suggested questions are grounded in indexed documents, and chat metrics include outcomes, token totals, model breakdown, and latency.
12. A two-tab Streamlit interface provides User Q&A and Admin document/metrics workflows; chat and UI tests run in CI with fake providers.

### Q&A, token metrics, and UI requirements

- Answer questions from retrieved active document chunks, cite source documents, and clearly report insufficient context when there are no matching indexed chunks.
- Keep chat generation behind a provider interface, configurable independently from embeddings; Ollama is the local default.
- Generate suggested questions from active indexed content and persist anonymous conversation turns with bounded history for continuity.
- Record question status, model/revision, retrieved source metadata, prompt/completion tokens, and latency. Expose aggregate metrics by model and recent activity.
- Provide a Streamlit UI with exactly two tabs: User for suggestions and cited Q&A; Admin for document upload, indexing/deletion, and token/latency metrics. Authentication is intentionally omitted for this local prototype.
- Bundle fictional sample knowledge under `resources/` and seed/index it on first startup when the database is empty, so the UI is usable immediately. Allow disabling seed data with configuration and do not overwrite an existing knowledge base.

## Local Embedding Research and Decision

The recommended first integration is Ollama as a local model runtime, behind an application-owned provider interface. Its official API accepts one text or a batch of texts, reports the model and vector output, and runs at a localhost endpoint; its documentation also advises using the same model for indexing and queries ([Ollama embeddings](https://docs.ollama.com/capabilities/embeddings), [Ollama `/api/embed`](https://docs.ollama.com/api/embed)). Model weights may need to be downloaded or preloaded once; inference then runs through the configured local service. This supports model switching while keeping model execution out of the FastAPI process.

Sentence Transformers is a suitable alternate local provider: it can load a model from a local directory or model identifier, run on CPU, and exposes query/document encoding methods for retrieval ([model API](https://sbert.net/docs/package_reference/sentence_transformer/model.html), [retrieval usage](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)). It requires a larger Python/PyTorch runtime in the application environment, so it is an optional adapter rather than a mandatory dependency for the first implementation.

PostgreSQL pgvector is the recommended vector store because it keeps vectors beside existing relational document metadata, supports exact and approximate nearest-neighbor search, and provides cosine distance and HNSW/IVFFlat indexes ([pgvector project documentation](https://github.com/pgvector/pgvector)). The current PostgreSQL container will need a pgvector-enabled image/extension before Module 3 indexing is implemented. SQLite remains useful for non-vector API tests, not as the production vector store.

No orchestration framework is required initially. A small provider interface plus direct Ollama HTTP client avoids coupling the domain model to LangChain/LlamaIndex while leaving room for those integrations if future workflows need them. Before fixing the laptop default model, benchmark candidate model quality, RAM use, and speed on the target machine; model selection stays configurable.
