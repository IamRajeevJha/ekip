"""Two-tab anonymous Streamlit interface for document Q&A and administration."""

import json
import os
import uuid

import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API = f"{API_BASE_URL}/api/v1"

st.set_page_config(page_title="Ekip Knowledge Assistant", page_icon="📚", layout="wide")
st.title("Ekip Knowledge Assistant")
st.caption("Ask questions grounded in your indexed documents, or manage the knowledge base.")


def api(method, path, **kwargs):
    """Call the local API and turn service errors into useful UI messages."""
    quiet_not_found = kwargs.pop("quiet_not_found", False)
    try:
        response = requests.request(method, f"{API}{path}", timeout=kwargs.pop("timeout", 180), **kwargs)
        if quiet_not_found and response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json() if response.content else {}
    except requests.RequestException as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        st.error(f"API request failed: {detail}")
        return None


@st.cache_data(ttl=60, show_spinner=False)
def load_openapi(base_url):
    """Load the API contract so the admin catalog always reflects the running API."""
    response = requests.get(f"{base_url}/openapi.json", timeout=10)
    response.raise_for_status()
    return response.json()


def render_api_catalog():
    """List every API operation and expose its OpenAPI details in the Admin tab."""
    with st.expander("API catalog", expanded=False):
        st.markdown(f"[Open interactive Swagger UI]({API_BASE_URL}/docs)")
        try:
            spec = load_openapi(API_BASE_URL)
        except requests.RequestException as exc:
            st.error(f"Could not load the API catalog: {exc}")
            return

        info = spec.get("info", {})
        operations = []
        for path, path_item in spec.get("paths", {}).items():
            for method, operation in path_item.items():
                method = method.upper()
                if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}:
                    continue
                operations.append({
                    "method": method,
                    "path": path,
                    "tag": (operation.get("tags") or ["Other"])[0],
                    "summary": operation.get("summary", ""),
                    "operation": operation,
                    "path_parameters": path_item.get("parameters", []),
                })
        operations.sort(key=lambda item: (item["tag"].lower(), item["path"], item["method"]))
        st.caption(f"{info.get('title', 'API')} · OpenAPI {spec.get('openapi', 'unknown')} · {len(operations)} endpoints")

        search = st.text_input("Search endpoints", placeholder="Path, method, or description", key="api-catalog-search").lower().strip()
        tags = sorted({item["tag"] for item in operations})
        selected_tag = st.selectbox("Filter by group", ["All groups", *tags], key="api-catalog-tag")
        visible = [item for item in operations if
                   (selected_tag == "All groups" or item["tag"] == selected_tag) and
                   (not search or search in " ".join((item["method"], item["path"], item["tag"], item["summary"], item["operation"].get("description", ""))).lower())]
        st.dataframe([{"Method": item["method"], "Path": item["path"], "Group": item["tag"], "Summary": item["summary"]} for item in visible],
                     width="stretch", hide_index=True)
        if not visible:
            st.info("No endpoints match those filters.")
            return

        selected = st.selectbox(
            "Inspect endpoint", visible,
            format_func=lambda item: f"{item['method']} {item['path']} — {item['summary']}",
            key="api-catalog-operation",
        )
        operation = selected["operation"]
        st.markdown(f"#### {selected['method']} `{selected['path']}`")
        if operation.get("description"):
            st.write(operation["description"])

        parameters = selected["path_parameters"] + operation.get("parameters", [])
        if parameters:
            st.markdown("**Parameters**")
            st.dataframe([{
                "Name": parameter.get("name", ""), "Location": parameter.get("in", ""),
                "Required": parameter.get("required", False), "Description": parameter.get("description", ""),
                "Schema": parameter.get("schema", {}),
            } for parameter in parameters], width="stretch", hide_index=True)

        request_body = operation.get("requestBody")
        if request_body:
            with st.expander("Request body schema"):
                st.caption("Required" if request_body.get("required") else "Optional")
                st.json(request_body.get("content", {}))

        responses = operation.get("responses", {})
        if responses:
            st.markdown("**Responses**")
            for status, response in responses.items():
                with st.expander(f"{status} · {response.get('description', '')}"):
                    st.json(response.get("content", {}) or {"description": response.get("description", "")})


def show_index_inspection(inspection):
    """Render chunk texts alongside the model and embedding metadata saved for them."""
    st.markdown(f"**Index #{inspection['index_id']}** · {inspection['status']} · `{inspection['provider']} / {inspection['model']}` · {inspection['dimensions']} dimensions · {inspection['chunk_count']} chunks")
    timing = st.columns(3)
    timing[0].metric("Text extraction", f"{inspection['extraction_duration_ms']} ms")
    timing[1].metric("Chunking", f"{inspection['chunking_duration_ms']} ms")
    timing[2].metric("Embedding", f"{inspection['embedding_duration_ms']} ms")
    st.caption(f"Chunk settings: {inspection['chunking_config']}")
    if not inspection["chunks"]:
        st.info("No chunks are available in this page of the index.")
        return
    st.dataframe([{
        "chunk": chunk["chunk_index"], "characters": chunk["end_char"] - chunk["start_char"],
        "source range": f"{chunk['start_char']}–{chunk['end_char']}", "strategy": chunk["metadata"].get("strategy", ""),
        "embedding dimensions": chunk["embedding_dimensions"], "vector norm": chunk["embedding_norm"],
    } for chunk in inspection["chunks"]], width="stretch", hide_index=True)
    selected_index = st.selectbox(
        "Inspect chunk text and its embedding preview",
        options=list(range(len(inspection["chunks"]))),
        format_func=lambda item: f"Chunk {inspection['chunks'][item]['chunk_index']}",
        key=f"inspect-chunk-{inspection['index_id']}-{inspection['offset']}",
    )
    chunk = inspection["chunks"][selected_index]
    st.text_area("Text sent to embedding model", chunk["text"], height=170, disabled=True, key=f"chunk-text-{chunk['chunk_id']}")
    st.caption(f"SHA-256: {chunk['content_hash']} · metadata: {chunk['metadata']}")
    st.write(f"Embedding preview · {chunk['embedding_dimensions']} dimensions · norm {chunk['embedding_norm']}")
    st.code(str(chunk["embedding_preview"]))
    if st.button("Load full embedding vector", key=f"load-vector-{chunk['chunk_id']}"):
        vector = api("GET", f"/indexing/documents/{inspection['document_id']}/chunks/{chunk['chunk_index']}/embedding")
        if vector:
            st.session_state.full_embedding = vector
    full_embedding = st.session_state.get("full_embedding") or {}
    if full_embedding.get("chunk_id") == chunk["chunk_id"]:
        st.caption(f"Complete stored vector · {full_embedding['dimensions']} values · `{full_embedding['model']}`")
        st.dataframe([{"dimension": index, "value": value} for index, value in enumerate(full_embedding["vector"])], height=280, width="stretch", hide_index=True)
        st.line_chart({"value": full_embedding["vector"]}, height=180)
    if inspection["has_more"]:
        st.caption(f"Showing {inspection['offset'] + len(inspection['chunks'])} of {inspection['chunk_count']} chunks.")
    page_columns = st.columns(2)
    if inspection["offset"] > 0 and page_columns[0].button("Previous 100 chunks", key=f"chunks-prev-{inspection['index_id']}-{inspection['offset']}"):
        st.session_state.index_inspection = api("GET", f"/indexing/documents/{inspection['document_id']}/chunks", params={"offset": max(0, inspection["offset"] - inspection["limit"]), "limit": inspection["limit"]})
        st.rerun()
    if inspection["has_more"] and page_columns[1].button("Next 100 chunks", key=f"chunks-next-{inspection['index_id']}-{inspection['offset']}"):
        st.session_state.index_inspection = api("GET", f"/indexing/documents/{inspection['document_id']}/chunks", params={"offset": inspection["offset"] + inspection["limit"], "limit": inspection["limit"]})
        st.rerun()


def show_rag_trace(trace):
    """Explain query embedding, vector matches, context assembly, and generation."""
    labels = {
        "query_embedding": "1. Embed the question",
        "vector_match": "2. Match against indexed chunks",
        "context_assembly": "3. Assemble source context",
        "chat_generation": "4. Generate the answer",
    }
    for step in trace:
        title = labels.get(step["step"], step["step"])
        if step.get("status") == "skipped":
            st.markdown(f"**{title}:** skipped — {step.get('reason', '')}")
        elif step["step"] == "query_embedding":
            st.markdown(f"**{title}:** {step['provider']} / `{step['model']}` produced a {step['dimensions']} dimensional query vector in {step['duration_ms']} ms.")
            st.caption(f"First eight vector values: {step['vector_preview']}")
        elif step["step"] == "vector_match":
            if "search_type" in step:
                st.markdown(f"**{title}:** `{step['search_type']}` search retrieved {step['matched_count']} results from {step['dense_candidate_count']} dense and {step['bm25_candidate_count']} BM25 candidates. Reranker: `{step['reranker']}`.")
                if step.get("min_similarity") is not None:
                    st.caption(f"Cosine similarity floor: {step['min_similarity']:.2f}")
                st.caption(f"{step.get('score_type')} scores: {step.get('ranking_scores', [])} · {step['duration_ms']} ms")
            else:
                st.markdown(f"**{title}:** cosine similarity over {step['candidate_count']} candidates; `{step.get('ranker', 'cosine')}` reranked them.")
                st.caption(f"Scores: {step.get('top_scores', [])} · {step['duration_ms']} ms")
        elif step["step"] == "context_assembly":
            st.markdown(f"**{title}:** included {len(step['source_citations'])} chunks ({', '.join(step['source_citations'])}), {step['prior_turns']} earlier turns, {step['context_characters']} context characters.")
        else:
            st.markdown(f"**{title}:** `{step['model']}` used {step['prompt_tokens']} prompt + {step['completion_tokens']} output tokens in {step['duration_ms']} ms.")
            if step.get("extractive_fallback_used"):
                st.caption("The model abstained, so the app returned the most relevant retrieved sentence with its source citation.")


if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "suggestions" not in st.session_state:
    payload = api("GET", "/chat/suggestions")
    st.session_state.suggestions = payload.get("suggestions", []) if payload else []

user_tab, admin_tab = st.tabs(["User", "Admin"])

with user_tab:
    st.subheader("Ask your documents")
    if st.button("Refresh suggested questions"):
        payload = api("GET", "/chat/suggestions")
        if payload:
            st.session_state.suggestions = payload.get("suggestions", [])
            st.rerun()
    if st.session_state.suggestions:
        st.write("Suggested questions")
        suggestion_cols = st.columns(min(3, len(st.session_state.suggestions)))
        for index, suggestion in enumerate(st.session_state.suggestions):
            if suggestion_cols[index % len(suggestion_cols)].button(suggestion, key=f"suggestion-{index}"):
                st.session_state.pending_question = suggestion
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        score_label = f"{source.get('score_type', 'cosine')} {source.get('rank_score', source.get('similarity', 0.0)):.3f}"
                        if source.get("similarity") is not None:
                            score_label += f" · cosine {source['similarity']:.3f}"
                        st.markdown(f"**[{source['citation']}] {source['document_title']}** · v{source['document_version']} · {score_label}")
                        st.write(source["text"])
            if message.get("usage"):
                usage = message["usage"]
                st.caption(f"Tokens: {usage['prompt_tokens']} prompt + {usage['completion_tokens']} response = {usage['total_tokens']} total · {message['duration_ms']} ms")
            if message.get("trace"):
                with st.expander("How the RAG answer was produced"):
                    show_rag_trace(message["trace"])

    prompt = st.chat_input("Ask a question about the indexed documents")
    search_type = st.selectbox("Search type", ["dense", "bm25", "hybrid"], key="chat-search-type", help="Dense uses embedding similarity; BM25 searches all indexed text; hybrid fuses independent dense and BM25 results.")
    reranker = st.selectbox("Reranker", ["none", "cross_encoder"], key="chat-reranker", help="The local cross-encoder can reorder retrieved candidates. Install and cache its model first.")
    prompt = prompt or st.session_state.pop("pending_question", None)
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and preparing an answer..."):
                result = api("POST", "/chat/ask", json={
                    "question": prompt,
                    "conversation_id": st.session_state.conversation_id,
                    "search_type": search_type,
                    "reranker": reranker,
                })
            if result:
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources"):
                        for source in result["sources"]:
                            score_label = f"{source.get('score_type', 'cosine')} {source.get('rank_score', source.get('similarity', 0.0)):.3f}"
                            if source.get("similarity") is not None:
                                score_label += f" · cosine {source['similarity']:.3f}"
                            st.markdown(f"**[{source['citation']}] {source['document_title']}** · v{source['document_version']} · {score_label}")
                            st.write(source["text"])
                if result.get("trace"):
                    with st.expander("How the RAG answer was produced"):
                        show_rag_trace(result["trace"])
                usage = result["usage"]
                st.caption(f"Tokens: {usage['prompt_tokens']} prompt + {usage['completion_tokens']} response = {usage['total_tokens']} total · {result['duration_ms']} ms · {result['model']}")
                st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": result["sources"], "trace": result.get("trace", []), "usage": usage, "duration_ms": result["duration_ms"]})

with admin_tab:
    st.subheader("Knowledge base administration")
    st.caption("This prototype has no sign-in. Anyone who can reach this page can manage documents and view metrics.")
    metrics = api("GET", "/chat/metrics")
    if metrics:
        cards = st.columns(5)
        cards[0].metric("Questions", metrics["questions"])
        cards[1].metric("Prompt tokens", metrics["prompt_tokens"])
        cards[2].metric("Response tokens", metrics["completion_tokens"])
        cards[3].metric("Total tokens", metrics["total_tokens"])
        cards[4].metric("Avg response", f"{metrics['average_response_ms']:.0f} ms")
        st.write(f"Successful: {metrics['successful_questions']} · Failed: {metrics['failed_questions']} · Suggestion generations: {metrics['suggestion_generations']}")
        with st.expander("Usage by model"):
            st.dataframe(metrics["by_model"], width="stretch", hide_index=True)
        with st.expander("Recent activity"):
            st.dataframe(metrics["recent"], width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Upload and index a document")
    uploaded = st.file_uploader("Choose a PDF, DOCX, or supported text file")
    category = st.text_input("Category (optional)")
    if uploaded and st.button("Upload and preview chunks", type="primary"):
        with st.status("Uploading, extracting text, then previewing chunks...", expanded=True) as progress:
            try:
                st.write("Step 1/2 · Store the original document and create its version record.")
                response = requests.post(f"{API}/documents", files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}, data={"category": category or ""}, timeout=180)
                response.raise_for_status()
                document = response.json()
                st.session_state.preview_document = document
                st.write("Step 2/2 · Extract document text and apply its selected chunking strategy.")
                chunk_response = requests.post(f"{API}/chunking/documents/{document['id']}", json={}, timeout=180)
                chunk_response.raise_for_status()
                st.session_state.chunk_preview = chunk_response.json()
                st.success(f"Extracted and split into {chunk_response.json()['chunk_count']} chunks using `{chunk_response.json()['selected_strategy']}`.")
                progress.update(label="Upload and chunk preview complete", state="complete")
                st.rerun()
            except requests.RequestException as exc:
                progress.update(label="Upload or chunk preview failed", state="error")
                st.error(f"Upload/index failed: {exc.response.text if exc.response is not None else exc}")

    if st.session_state.get("preview_document") and st.session_state.get("chunk_preview"):
        preview_document = st.session_state.preview_document
        chunk_preview = st.session_state.chunk_preview
        st.markdown(f"##### Chunk preview · {preview_document['title']}")
        st.caption(f"Selected strategy: `{chunk_preview['selected_strategy']}` · {chunk_preview['chunk_count']} chunks. This preview shows the exact text units that will be embedded.")
        st.dataframe([{
            "chunk": chunk["index"], "characters": len(chunk["text"]),
            "source range": f"{chunk['start_char']}–{chunk['end_char']}", "metadata": chunk["metadata"],
        } for chunk in chunk_preview["chunks"]], width="stretch", hide_index=True)
        preview_choice = st.selectbox("Preview chunk text", range(len(chunk_preview["chunks"])), key=f"preview-chunk-{preview_document['id']}")
        st.text_area("Chunk content", chunk_preview["chunks"][preview_choice]["text"], height=170, disabled=True, key=f"preview-text-{preview_document['id']}")
        if st.button("Generate and store embeddings", type="primary", key=f"index-upload-{preview_document['id']}"):
            with st.status("Indexing document...", expanded=True) as progress:
                try:
                    st.write("Step 1 · Re-extract and chunk the stored document using the same settings.")
                    index_response = requests.post(f"{API}/indexing/documents/{preview_document['id']}", json={}, timeout=600)
                    index_response.raise_for_status()
                    indexed = index_response.json()
                    st.write(f"Step 2 · Generate {indexed['dimensions']} dimensional vectors with `{indexed['model']}` and save them with each chunk.")
                    inspection = requests.get(f"{API}/indexing/documents/{preview_document['id']}/chunks", timeout=180)
                    inspection.raise_for_status()
                    st.session_state.index_inspection = inspection.json()
                    st.session_state["admin-selected-document"] = preview_document["id"]
                    progress.update(label="Embedding and indexing complete", state="complete")
                    st.rerun()
                except requests.RequestException as exc:
                    progress.update(label="Indexing failed", state="error")
                    st.error(f"Indexing failed: {exc.response.text if exc.response is not None else exc}")

    st.markdown("#### Documents")
    docs = api("GET", "/documents", params={"page": 1, "page_size": 100})
    if docs and docs.get("items"):
        st.caption("Select a document below to update its details or file version, inspect its complete chunk embeddings, reindex it, or delete it.")
        status_by_id = {}
        for document in docs["items"]:
            status_by_id[document["id"]] = api("GET", f"/indexing/documents/{document['id']}/status", quiet_not_found=True)
        st.dataframe([{
            "ID": document["id"], "Document": document["title"],
            "Category": document["category"] or "uncategorized", "Version": document["current_version"],
            "Document status": document["status"],
            "Index": (status_by_id[document["id"]] or {}).get("status", "Not indexed"),
            "Chunks": (status_by_id[document["id"]] or {}).get("chunk_count", 0),
            "Embedding model": (status_by_id[document["id"]] or {}).get("model", "—"),
        } for document in docs["items"]], width="stretch", hide_index=True)

        doc_by_id = {document["id"]: document for document in docs["items"]}
        last_inspection = st.session_state.get("index_inspection") or {}
        default_document_id = last_inspection.get("document_id")
        selected_id = st.selectbox(
            "Choose a document to manage",
            options=list(doc_by_id),
            format_func=lambda document_id: f"{doc_by_id[document_id]['title']} · ID {document_id}",
            index=list(doc_by_id).index(default_document_id) if default_document_id in doc_by_id else 0,
            key="admin-selected-document",
        )
        selected_document = doc_by_id[selected_id]
        selected_status = status_by_id[selected_id]
        action_tabs = st.tabs(["Update document", "Inspect chunks & embeddings", "Reindex / delete"])

        with action_tabs[0]:
            st.caption("Edit document details and custom chunking settings. Reindex after changing chunk settings to apply them to stored vectors.")
            with st.form(f"edit-document-{selected_id}"):
                edit_title = st.text_input("Title", value=selected_document["title"])
                edit_category = st.text_input("Category", value=selected_document["category"] or "")
                edit_tags = st.text_input("Tags (comma separated)", value=", ".join(selected_document["tags"]))
                edit_metadata = st.text_area(
                    "Custom metadata (JSON)",
                    value=json.dumps(selected_document["custom_metadata"], indent=2),
                    height=180,
                    help="Keep the existing metadata or edit it. Chunking defaults can be set under the 'chunking' key.",
                )
                save_metadata = st.form_submit_button("Save document changes", type="primary")
            if save_metadata:
                try:
                    if not edit_title.strip():
                        raise ValueError("Title cannot be empty.")
                    metadata = json.loads(edit_metadata or "{}")
                    if not isinstance(metadata, dict):
                        raise ValueError("Custom metadata must be a JSON object.")
                    updated = api("PATCH", f"/documents/{selected_id}", json={
                        "title": edit_title.strip(), "category": edit_category.strip() or None,
                        "tags": [tag.strip() for tag in edit_tags.split(",") if tag.strip()],
                        "custom_metadata": metadata,
                    })
                    if updated:
                        st.success(f"Updated '{updated['title']}'.")
                        st.rerun()
                except (json.JSONDecodeError, ValueError) as exc:
                    st.error(f"Could not save metadata: {exc}")
            st.divider()
            replacement_file = st.file_uploader("Upload a replacement as the next document version", key=f"version-file-{selected_id}")
            if replacement_file and st.button("Upload new version", key=f"version-upload-{selected_id}"):
                try:
                    response = requests.post(
                        f"{API}/documents/{selected_id}/versions",
                        files={"file": (replacement_file.name, replacement_file.getvalue(), replacement_file.type or "application/octet-stream")},
                        timeout=180,
                    )
                    response.raise_for_status()
                    st.session_state.pop("index_inspection", None)
                    st.success("New version saved. Reindex the document to generate vectors for this version.")
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Version upload failed: {exc.response.text if exc.response is not None else exc}")

        with action_tabs[1]:
            st.markdown(f"**{selected_document['title']}** · {selected_status['chunk_count'] if selected_status else 0} chunks · {selected_status['model'] if selected_status else 'not indexed'}")
            if selected_status and st.button("Load chunks and embeddings", type="primary", key=f"load-inspection-{selected_id}"):
                inspection = api("GET", f"/indexing/documents/{selected_id}/chunks", params={"offset": 0, "limit": 100})
                if inspection:
                    st.session_state.index_inspection = inspection
                    st.session_state.inspect_document_id = selected_id
                    st.session_state.full_embedding = None
                    st.rerun()
            current_inspection = st.session_state.get("index_inspection") or {}
            if current_inspection.get("document_id") == selected_id:
                show_index_inspection(current_inspection)
            elif not selected_status:
                st.info("This document has not been indexed. Index it first to inspect its embeddings.")

        with action_tabs[2]:
            if st.button("Reindex document", key=f"reindex-{selected_id}", disabled=not bool(selected_status)):
                with st.spinner("Re-extracting, chunking, and regenerating vectors..."):
                    indexed = api("POST", f"/indexing/documents/{selected_id}", json={}, timeout=600)
                if indexed:
                    st.success(f"Reindexed {indexed['chunk_count']} chunks using {indexed['model']} ({indexed['dimensions']} dimensions).")
                    st.rerun()
            st.divider()
            confirm_delete = st.checkbox(f"I understand this permanently deletes {selected_document['title']} and its stored files", key=f"confirm-delete-{selected_id}")
            if st.button("Delete selected document", type="secondary", disabled=not confirm_delete, key=f"delete-{selected_id}"):
                deleted = api("DELETE", f"/documents/{selected_id}")
                if deleted is not None:
                    st.session_state.pop("index_inspection", None)
                    st.session_state.pop("inspect_document_id", None)
                    st.success("Document and its indexed vectors were deleted.")
                    st.rerun()
    else:
        st.info("No documents are stored yet. Upload a document above; update, embedding inspection, reindex, and delete controls appear here afterward.")

    if st.button("Refresh metrics and documents"):
        st.rerun()

    render_api_catalog()
