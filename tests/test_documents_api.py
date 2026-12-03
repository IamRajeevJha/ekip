def test_upload_get_list_and_metadata_update(client):
    upload = client.post(
        "/api/v1/documents",
        files={"file": ("guide.txt", b"first contents", "text/plain")},
        data={"category": "handbook", "uploaded_by": "tester"},
    )
    assert upload.status_code == 201
    document = upload.json()
    document_id = document["id"]
    assert document["current_version"] == 1
    assert document["versions"][0]["file_name"] == "guide.txt"

    fetched = client.get(f"/api/v1/documents/{document_id}")
    assert fetched.status_code == 200
    assert fetched.json()["category"] == "handbook"

    listing = client.get("/api/v1/documents", params={"category": "handbook", "page": 1})
    assert listing.status_code == 200
    assert listing.json()["total"] == 1
    assert listing.json()["items"][0]["id"] == document_id

    updated = client.patch(
        f"/api/v1/documents/{document_id}",
        json={"title": "Updated guide", "tags": ["internal"], "custom_metadata": {"owner": "ops"}},
    )
    assert updated.status_code == 200
    assert updated.json()["title"] == "Updated guide"
    assert updated.json()["tags"] == ["internal"]
    assert updated.json()["custom_metadata"] == {"owner": "ops"}


def test_version_history_and_download_previous_version(client):
    created = client.post(
        "/api/v1/documents", files={"file": ("notes.txt", b"version one", "text/plain")}
    ).json()
    document_id = created["id"]

    changed = client.post(
        f"/api/v1/documents/{document_id}/versions",
        files={"file": ("notes.txt", b"version two", "text/plain")},
    )
    assert changed.status_code == 201
    assert changed.json()["current_version"] == 2
    assert len(client.get(f"/api/v1/documents/{document_id}/versions").json()) == 2

    current = client.get(f"/api/v1/documents/{document_id}/download")
    previous = client.get(f"/api/v1/documents/{document_id}/download", params={"version": 1})
    assert current.content == b"version two"
    assert previous.content == b"version one"


def test_rejects_duplicate_and_unsupported_files(client):
    file_data = {"file": ("same.txt", b"identical payload", "text/plain")}
    assert client.post("/api/v1/documents", files=file_data).status_code == 201
    duplicate = client.post("/api/v1/documents", files=file_data)
    unsupported = client.post(
        "/api/v1/documents", files={"file": ("program.exe", b"payload", "application/octet-stream")}
    )
    assert duplicate.status_code == 409
    assert unsupported.status_code == 422


def test_bulk_upload_isolates_invalid_file_and_delete_removes_document(client):
    response = client.post(
        "/api/v1/documents/bulk",
        files=[
            ("files", ("valid.txt", b"good", "text/plain")),
            ("files", ("invalid.exe", b"bad", "application/octet-stream")),
        ],
    )
    assert response.status_code == 200
    assert response.json()["succeeded"] == 1
    assert response.json()["failed"] == 1

    document_id = response.json()["results"][0]["document"]["id"]
    deleted = client.delete(f"/api/v1/documents/{document_id}")
    missing = client.get(f"/api/v1/documents/{document_id}")
    assert deleted.status_code == 204
    assert missing.status_code == 404


def test_swagger_schema_exposes_document_endpoints(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert "/api/v1/documents/bulk" in paths
    assert paths["/api/v1/documents"]["post"]["summary"] == "Upload a document"
    assert "/api/v1/documents/{document_id}/download" in paths
