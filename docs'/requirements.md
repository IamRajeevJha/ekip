# Enterprise RAG Platform – Functional Requirements

# Module 1: Document Management

## 1. Document Upload

- The system must support uploading a single document.
- The system must support uploading multiple documents in a single request.
- The system must support bulk document ingestion.
- The system must support the following file formats:
  - PDF
  - DOCX
  - TXT
  - Markdown (MD)
  - HTML
  - CSV
  - JSON
  - Excel (XLSX, XLS)
  - Java
  - Python
  - JavaScript
  - SQL
- The system must support large documents.
- The system must provide document preview where supported.
- The system must validate file type, extension, size, and content before accepting uploads.
- The system must reject unsupported or corrupted files with meaningful error messages.

## 2. Document Metadata Management

- The system must automatically capture document metadata.
- Metadata should include:
  - Document ID
  - File name
  - File type
  - File size
  - Upload timestamp
  - Last modified timestamp
  - Uploaded by
  - Document version
  - Processing status
- The system must preserve original document metadata.
- Users must be able to add custom metadata.
- The system must support document categorization and tagging.
- The system must support filtering documents using metadata.

## 3. Duplicate Detection

- The system must identify duplicate documents using file checksums.
- The system must avoid unnecessary duplicate processing.
- The system must detect whether an uploaded document already exists.
- The system must support configurable duplicate-handling behavior.

## 4. Document Listing and Retrieval

- The system must provide an API to list uploaded documents.
- Users must be able to retrieve document details using document ID.
- The system must support pagination.
- The system must support filtering by file type, status, category, and upload date.
- The system must provide access to original uploaded documents.
- The system must support document preview.

## 5. Document Update and Version Management

- Users must be able to update an existing document.
- The system must detect document changes.
- Every document update must create a new version.
- The system must maintain document version history.
- Users must be able to retrieve previous versions.
- The system must maintain the relationship between different versions of a document.
- Updating a document must trigger the required downstream processing.

## 6. Document Deletion

- Users must be able to delete a document.
- The system must support deletion of individual documents.
- The system must support bulk document deletion.
- Document deletion must trigger the required downstream cleanup.
- The system must maintain consistency between document metadata and associated processing records.

## 7. Document Processing Status

- The system must maintain the lifecycle status of every document.
- The system must track the following statuses:
  - UPLOADED
  - VALIDATING
  - PENDING
  - PROCESSING
  - COMPLETED
  - FAILED
  - DELETED
- Users must be able to retrieve the current processing status.
- The system must record processing errors and failure reasons.
- The system must track processing timestamps and duration.

## 8. Failure Handling and Reprocessing

- A failure in processing one document must not affect other documents in a bulk upload.
- The system must support retrying failed document ingestion.
- The system must avoid duplicate processing during retries.
- The system must support incremental document ingestion.
- The system must support resumable ingestion jobs.
- The system must maintain processing state across failures.

## 9. Document Access Management

- The system must support document-level access permissions.
- Administrators must be able to manage document access.
- Users must only access documents for which they have permission.
- The system must enforce authorization when retrieving, updating, or deleting documents.

## 10. Downstream Integration

- Successfully processed documents must become available for subsequent RAG indexing and retrieval.
- Document updates must trigger downstream reprocessing.
- Document deletion must trigger downstream index cleanup.
- Module 1 must expose clear interfaces for integration with subsequent modules.
- Document ingestion must be designed to work with asynchronous processing.

---

## Acceptance Criteria

1. An administrator can upload a single document or multiple documents.
2. All agreed supported file formats are accepted and validated.
3. Duplicate documents are identified.
4. Document metadata is stored and retrievable.
5. Documents can be listed, retrieved, updated, and deleted.
6. Document version history is maintained.
7. Processing status is available at document level.
8. Failed documents can be retried independently.
9. Bulk ingestion supports failure isolation and resumability.
10. Document-level access permissions are enforced.
11. Successfully processed documents are available to downstream RAG modules.
12. All major functionalities have automated test coverage.

---

# Module 2: Document Parsing and Chunking

## 1. Document Text Extraction

- The system must read the current stored document version for an indexing/preview run.
- The system must extract text from PDF, Word DOCX, UTF-8 text, Markdown, and supported source files.
- PDF extraction must support PDFs with a text layer. Scanned/image-only PDFs must return a clear message that OCR is required; OCR is not part of this module.
- Corrupt and unsupported documents must fail with an actionable error and must not produce partial successful chunks.
- Legacy binary Word `.doc` files are not included; use DOCX unless additional parser support is approved.

## 2. Chunking Strategies

- The system must support fixed-size character chunks, word-count chunks, sentence chunks, paragraph chunks, recursive structural splitting, Markdown heading-aware splitting, code-aware splitting, and lexical-similarity sentence grouping.
- The system must expose a strategy interface and registry. Adding a strategy must not require changes to the chunking service's strategy dispatch.
- Automatic strategy selection must consider filename/file type. Per-document defaults may be stored under `custom_metadata.chunking`; request fields may override those defaults for one run.
- Chunk size and overlap must be validated. The word-count strategy counts whitespace-delimited words, not model-specific subword tokens.
- Each chunk response must include order/index, text, offsets where source boundaries can be maintained, and strategy-specific metadata such as the Markdown heading.
- Module 2 returns chunks but does not persist them. Durable chunk records and embeddings belong to Module 3.

## 3. Module 2 API and Acceptance Criteria

- A preview endpoint must chunk caller-supplied extracted text.
- A stored-document endpoint must extract and chunk the current document version.
- A strategy-catalog endpoint must list the registered strategies and explain automatic selection.
- All built-in strategies, runtime configuration precedence, custom strategy registration, and parser failure cases must have automated tests.
- API schemas and Swagger documentation must describe available options and limits.

Acceptance:

1. Stored PDF and DOCX examples are extracted and chunked successfully.
2. UTF-8 text and supported source files work through the same stored-document flow.
3. A custom strategy can be registered and selected without editing service dispatch logic.
4. Request-level settings override document defaults, while absent request settings use document defaults and then system defaults.
5. Empty extraction, invalid configuration, and unsupported formats return clear client errors.

---

# Module 3: Local Embedding and Vector Indexing

## 1. Local Embedding Runtime and Model Configuration

- Embeddings must be generated locally by default using an Ollama-compatible local service running on the user's machine or local network.
- Model weights may be downloaded or preloaded once; normal embedding inference must remain on the configured local runtime.
- The Ollama base URL and embedding model name must be runtime configuration, not constants in service code. The model can be changed without replacing the indexing API.
- Provide a laptop installation/setup guide: install or verify Ollama, pull/load the configured embedding model, set the application URL/model configuration, and check connectivity, returned vector count, and dimensions before indexing.
- The application must use an `EmbeddingProvider` interface. The first provider uses the Ollama embedding API; an alternate provider (for example, Sentence Transformers loading a local model path and using CPU) can be added behind that interface.
- An orchestration framework such as LangChain or LlamaIndex is optional, not a requirement for the first implementation. A small adapter is preferred unless a concrete framework feature is needed.
- The provider must support batches and configurable batch size, timeout, and local runtime options. It must validate response count, finite values, and vector dimensions.
- The system must not transmit document text to a cloud embedding provider by default. Tests must use a fake provider and must not download models or require a live local embedding server.
- Provide a separate opt-in local integration test that uses a real local model and actual PDF/DOCX content (not mocked text or embeddings) through extraction, chunking, embedding, persistence, and vector search.
- The local integration run must verify finite non-empty vectors, consistent dimensions, saved provider/model identity, successful retrieval of a known relevant sample chunk, and report elapsed time and model configuration.
- Keep a small, non-sensitive sample corpus and expected query/result assertions available for repeatable local validation. Do not put private user documents, model weights, or generated embeddings in Git.

## 2. Chunk and Embedding Persistence

- Persist each chunk with its document ID, document-version ID, chunk order, content, source offsets where available, chunk metadata, and a content hash.
- Persist embedding generation metadata including provider, model/revision where available, vector dimension, and generation timestamp.
- Use PostgreSQL with the pgvector extension for the production embedding store. Store the vector and chunk/document metadata in a relationally traceable structure.
- Initially maintain one active embedding model/index generation per deployment, or isolate model generations explicitly. Never mix vectors with incompatible dimensions or models in a searchable generation.
- When the configured model changes, require a new index generation or a full re-embedding before queries use it. Use the same model and compatible query/document encoding for both document and query vectors.
- Reindexing the same document version and configuration must be idempotent. A new document version must produce a distinct index generation; document deletion must clean up associated chunk and embedding rows.
- Model weights and generated vector artifacts must not be committed to Git.

## 3. Indexing, Search, and Status APIs

- Provide an API operation to index/reindex the current stored document version by composing extraction, chunking, embedding, and persistence.
- Provide an API operation to retrieve indexing status, timestamps, model identity, and actionable failure information.
- Provide an API operation to remove a document's indexed chunks/vectors.
- Provide vector similarity search with a configurable top-K limit, optional similarity threshold, and document metadata filters. Results must include document ID, version, chunk ID/order, chunk text, and similarity score.
- Use cosine distance by default. A query must be embedded through the same configured model used by its selected index.
- The initial implementation may process synchronously for laptop use. Keep indexing orchestration behind a service boundary so a worker can be introduced later without requiring Celery, Redis, or a message broker now.
- Enable pgvector in the Postgres development/deployment image and database before applying Module 3 schema. SQLite may remain the backend for unit/API tests using a fake vector repository/provider.

## 4. Research Notes and Framework Choice

- Ollama's official embedding API accepts either one text or a batch, returns the model and vector arrays, and serves requests at a local endpoint. Model weights may need an initial download/preload. Its documentation recommends using the same model for indexing and querying: https://docs.ollama.com/capabilities/embeddings and https://docs.ollama.com/api/embed.
- Sentence Transformers can load a model by local path or model identifier, run on CPU, and offers `encode_query`/`encode_document` patterns for retrieval: https://sbert.net/docs/package_reference/sentence_transformer/model.html and https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html.
- pgvector stores vectors with PostgreSQL records and supports cosine distance, exact nearest neighbors, and approximate HNSW/IVFFlat indexes: https://github.com/pgvector/pgvector.
- Decision: start with Ollama as the local runtime and an application-owned provider interface. Keep Sentence Transformers as an optional alternate adapter because it brings a larger PyTorch runtime into the API environment. Do not add LangChain/LlamaIndex unless later requirements need their orchestration features.
- Select the default embedding model after measuring memory use, throughput, language quality, and license on the target laptop. Keep model name configurable and record it for every index generation.

## 5. Module 3 Acceptance Criteria

1. A stored document can be indexed end-to-end locally without a cloud embedding account.
2. Changing the configured Ollama model is possible without source-code changes, and reindexing prevents mixed-model vectors.
3. A test fake provider exercises batch generation, persistence, status, retries/idempotency, deletion cleanup, and search without downloading a model.
4. Search results include document/version/chunk provenance and are ranked by the selected vector distance.
5. GitHub Actions runs the module tests without Ollama or pgvector services when using test adapters; a separate integration job may verify the real PostgreSQL/pgvector path.
6. A documented laptop validation procedure installs/loads the configured model and passes the opt-in end-to-end test using actual sample PDF/DOCX documents and the live local model.
7. Module 3 is not complete until this real local-model run has been executed and its model/configuration, test data description, and retrieval results are recorded as evidence.

## 6. Grounded Q&A, Usage Metrics, and Streamlit UI

- Answer user questions using retrieved active document chunks, with source citations and an insufficient-context response when no relevant content is found.
- Keep chat generation behind a provider interface and configurable local model independent from the embedding model; Ollama is the initial local provider.
- Suggest useful questions grounded in active indexed documents. Conversations may use a bounded number of prior turns for continuity; no sign-in or user identity is required for this local prototype.
- Persist prompt/completion tokens, response latency, model/revision, question outcome, and retrieved source references. Show aggregate counts, token totals, average latency, model breakdown, and recent activity.
- Show the RAG execution trace for each question: query embedding model/dimensions, vector matching method/scores/threshold, selected source chunks, and generation model/token usage/timing.
- During ingestion, display the extracted chunk preview before indexing. After embedding, show chunk content, strategy metadata, model/dimensions, stage durations, and a short embedding-vector preview.
- Provide a Streamlit interface with two tabs only: User for suggested questions and Q&A; Admin for upload/index/delete operations and usage metrics. Both tabs are unauthenticated in this prototype.
- CI must test chat with fake embedding/chat providers and must not download or invoke local models.
- Bundle fictional sample content under `resources/` and add/index it on startup when no active documents exist; skip seeding for a non-empty database and allow disabling it through configuration.

Acceptance:

1. Questions about indexed PDF/DOCX/text content return cited answers with token counts.
2. Questions with no relevant source return a clear insufficient-context message.
3. Suggested questions use active indexed content and their model token usage is recorded.
4. Metrics aggregate prompt/completion/total tokens, question outcomes, model usage, and response latency.
5. The Streamlit User and Admin tabs complete their workflows through the API without authentication.

---
