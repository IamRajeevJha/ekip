"""Two-tab anonymous Streamlit interface for document Q&A and administration."""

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
    } for chunk in inspection["chunks"]], use_container_width=True, hide_index=True)
    selected_index = st.selectbox(
        "Inspect chunk text and its embedding preview",
        options=list(range(len(inspection["chunks"]))),
        format_func=lambda item: f"Chunk {inspection['chunks'][item]['chunk_index']}",
        key=f"inspect-chunk-{inspection['index_id']}-{inspection['offset']}",
    )
    chunk = inspection["chunks"][selected_index]
    st.text_area("Text sent to embedding model", chunk["text"], height=170, disabled=True, key=f"chunk-text-{chunk['chunk_id']}")
    st.caption(f"SHA-256: {chunk['content_hash']} · metadata: {chunk['metadata']}")
    st.write("First eight embedding values (the full vector is stored internally):")
    st.code(str(chunk["embedding_preview"]))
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
            st.markdown(f"**{title}:** cosine similarity over {step['candidate_count']} candidates; {step['matched_count']} passed the {step['min_similarity']:.2f} threshold.")
            st.caption(f"Top matching scores: {step['top_scores']} · {step['duration_ms']} ms")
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
                        st.markdown(f"**[{source['citation']}] {source['document_title']}** · v{source['document_version']} · similarity {source['similarity']:.3f}")
                        st.write(source["text"])
            if message.get("usage"):
                usage = message["usage"]
                st.caption(f"Tokens: {usage['prompt_tokens']} prompt + {usage['completion_tokens']} response = {usage['total_tokens']} total · {message['duration_ms']} ms")
            if message.get("trace"):
                with st.expander("How the RAG answer was produced"):
                    show_rag_trace(message["trace"])

    prompt = st.chat_input("Ask a question about the indexed documents")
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
                })
            if result:
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources"):
                        for source in result["sources"]:
                            st.markdown(f"**[{source['citation']}] {source['document_title']}** · v{source['document_version']} · similarity {source['similarity']:.3f}")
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
            st.dataframe(metrics["by_model"], use_container_width=True, hide_index=True)
        with st.expander("Recent activity"):
            st.dataframe(metrics["recent"], use_container_width=True, hide_index=True)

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
        } for chunk in chunk_preview["chunks"]], use_container_width=True, hide_index=True)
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
                    progress.update(label="Embedding and indexing complete", state="complete")
                    st.rerun()
                except requests.RequestException as exc:
                    progress.update(label="Indexing failed", state="error")
                    st.error(f"Indexing failed: {exc.response.text if exc.response is not None else exc}")

    if st.session_state.get("index_inspection"):
        st.markdown("##### What was indexed and embedded")
        show_index_inspection(st.session_state.index_inspection)

    st.markdown("#### Documents")
    docs = api("GET", "/documents", params={"page": 1, "page_size": 100})
    if docs:
        for document in docs["items"]:
            with st.container(border=True):
                col_info, col_status, col_index, col_inspect, col_delete = st.columns([5, 3, 1, 2, 1])
                col_info.markdown(f"**{document['title']}**  \nID {document['id']} · {document['category'] or 'uncategorized'} · v{document['current_version']}")
                status = api("GET", f"/indexing/documents/{document['id']}/status", quiet_not_found=True)
                col_status.write(f"{status['status']} · {status['chunk_count']} chunks · {status['model']}" if status else "Not indexed")
                if col_index.button("Reindex", key=f"reindex-{document['id']}"):
                    indexed = api("POST", f"/indexing/documents/{document['id']}", json={}, timeout=600)
                    if indexed:
                        st.success(f"Index status: {indexed['status']}, {indexed['chunk_count']} chunks")
                        st.rerun()
                if col_inspect.button("Inspect chunks", key=f"inspect-{document['id']}"):
                    st.session_state.inspect_document_id = document["id"]
                    st.rerun()
                if col_delete.button("Delete", key=f"delete-{document['id']}"):
                    if api("DELETE", f"/documents/{document['id']}") is not None:
                        st.rerun()

    if st.button("Refresh metrics and documents"):
        st.rerun()

    if st.session_state.get("inspect_document_id"):
        selected_id = st.session_state.inspect_document_id
        previous_inspection = st.session_state.get("index_inspection") or {}
        offset = previous_inspection.get("offset", 0) if previous_inspection.get("document_id") == selected_id else 0
        inspection = api("GET", f"/indexing/documents/{selected_id}/chunks", params={"offset": offset, "limit": 100})
        if inspection:
            st.session_state.index_inspection = inspection
            st.markdown("#### Indexed chunk and embedding inspection")
            show_index_inspection(inspection)
