# Module 1 Architecture

The module is a FastAPI modular monolith. Routes in `app/api/v1` delegate lifecycle operations to `DocumentService`. `FileProcessingService` validates configured extension, size, non-empty content, selected detectable signatures, JSON syntax, and calculates SHA-256. `StorageService` delegates physical operations to `LocalStorage`. `DocumentRepository` owns SQLAlchemy queries and persistence. Pydantic schemas are kept separate from ORM models.

PostgreSQL is configured through `DATABASE_URL`; local SQLite is the default for a zero-service development start. Files are stored under `STORAGE_ROOT`. Each logical document has one or more immutable version records; metadata edits do not create file versions. Deletion removes the document and its version rows and stored files.

No separate validation, checksum, or version service is used. The module does not add migrations, queues, caching, authentication, document parsing, or RAG processing.
