# Module 1 Requirements

Module 1 provides document upload, validation, checksum based duplicate detection, local file storage, metadata management, listing, retrieval, version history, original file download, and deletion through a versioned REST API.

Supported extensions are configured with `SUPPORTED_EXTENSIONS`; the default list covers PDF, DOCX, TXT, Markdown, HTML, CSV, JSON, XLSX, XLS, Java, Python, JavaScript, and SQL. Upload size is controlled by `MAX_UPLOAD_SIZE`. The default duplicate policy rejects identical content and can be changed with `DUPLICATE_POLICY`.

The module stores metadata in PostgreSQL through SQLAlchemy 2.0 and files on the local filesystem. It does not parse, OCR, index, chunk, embed, authenticate users, authorize access, or dispatch downstream work. These are outside this module's defined implementation scope.
