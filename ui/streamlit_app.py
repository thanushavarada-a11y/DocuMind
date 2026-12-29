"""Streamlit web interface for DocuMind.

Generates a unique UUID per browser session (stored in ``st.session_state``),
sends it as the ``X-Session-ID`` header on every FastAPI call, and provides
PDF upload/status polling, document management, document filtering, and cited
chat Q&A.
"""

import os
import time
from typing import Any
from uuid import uuid4

import httpx
import streamlit as st

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
NOT_FOUND_TEXT: str = "I couldn't find this in the uploaded documents."
POLL_INTERVAL_SECONDS: float = 1.5
MAX_POLL_ATTEMPTS: int = 120


def _get_session_id() -> str:
    """Return a stable UUID unique to this browser session."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid4())
    return str(st.session_state["session_id"])


def _headers() -> dict[str, str]:
    """Return HTTP headers required by the DocuMind API."""
    return {"X-Session-ID": _get_session_id()}


def _friendly_error_message(response: httpx.Response) -> str:
    """Map HTTP status codes from the backend into beginner-friendly messages."""
    try:
        detail = response.json().get("detail", "")
    except ValueError:
        detail = ""

    if response.status_code == 429:
        return "Too many requests right now — please wait about a minute and try again."
    if response.status_code == 413:
        return detail or "That file is too large or has too many pages. Please upload a smaller PDF."
    if response.status_code == 503:
        return "The AI service is temporarily unavailable. Please try again in a moment."
    if detail:
        return str(detail)
    return f"Request failed with status {response.status_code}."


def _fetch_documents() -> list[dict[str, Any]]:
    """Load documents belonging to the current browser session."""
    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.get(f"{API_BASE_URL}/documents", headers=_headers())
        if response.status_code == 200:
            return list(response.json().get("documents", []))
        st.sidebar.error(_friendly_error_message(response))
    except httpx.RequestError:
        st.sidebar.warning("Cannot reach the DocuMind API. Make sure the backend is running.")
    return []


def _delete_document(filename: str) -> None:
    """Delete a single document from the current session."""
    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.delete(
                f"{API_BASE_URL}/documents/{filename}",
                headers=_headers(),
            )
        if response.status_code == 200:
            st.sidebar.success(f"Deleted {filename}.")
        else:
            st.sidebar.error(_friendly_error_message(response))
    except httpx.RequestError:
        st.sidebar.error("Could not connect to the backend to delete the file.")


def _upload_and_poll(uploaded_files: list[Any]) -> None:
    """Upload PDFs to ``POST /ingest`` and poll job status until completion."""
    multipart_files = [
        ("files", (uploaded.name, uploaded.getvalue(), "application/pdf"))
        for uploaded in uploaded_files
    ]

    try:
        with httpx.Client(timeout=60.0) as client:
            start_response = client.post(
                f"{API_BASE_URL}/ingest",
                headers=_headers(),
                files=multipart_files,
            )
            if start_response.status_code != 202:
                st.sidebar.error(_friendly_error_message(start_response))
                return

            job_id = start_response.json()["job_id"]
            status_placeholder = st.sidebar.empty()
            progress_bar = st.sidebar.progress(0, text="Queued for indexing...")

            for attempt in range(1, MAX_POLL_ATTEMPTS + 1):
                poll_response = client.get(
                    f"{API_BASE_URL}/ingest/status/{job_id}",
                    headers=_headers(),
                )
                if poll_response.status_code != 200:
                    progress_bar.empty()
                    status_placeholder.error(_friendly_error_message(poll_response))
                    return

                job = poll_response.json()
                job_status = job.get("status", "queued")

                if job_status == "completed":
                    progress_bar.progress(100, text="Indexing complete!")
                    st.session_state["ingest_feedback"] = {
                        "type": "success",
                        "message": (
                            f"Indexed {job['files_processed']} file(s): "
                            f"{job['chunks_created']} new chunk(s), "
                            f"{job['chunks_skipped']} skipped."
                        ),
                        "warnings": list(job.get("warnings", [])),
                    }
                    return

                if job_status == "failed":
                    progress_bar.empty()
                    st.session_state["ingest_feedback"] = {
                        "type": "error",
                        "message": job.get("error") or "Ingestion failed.",
                        "warnings": [],
                    }
                    return

                pct = min(90, 10 + attempt * 5)
                progress_bar.progress(pct, text=f"Status: {job_status}...")
                time.sleep(POLL_INTERVAL_SECONDS)

            progress_bar.empty()
            status_placeholder.warning(
                "Indexing is still running in the background. Refresh shortly to see your files."
            )
    except httpx.RequestError:
        st.sidebar.error("Could not connect to the backend API.")


def _ask_backend(question: str, selected_docs: list[str]) -> dict[str, Any]:
    """Send a question to ``POST /ask`` and return ``{answer, sources}`` or ``{error}``."""
    payload: dict[str, Any] = {"question": question}
    if selected_docs:
        payload["documents"] = selected_docs

    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                f"{API_BASE_URL}/ask",
                headers=_headers(),
                json=payload,
            )
        if response.status_code == 200:
            return dict(response.json())
        return {"error": _friendly_error_message(response)}
    except httpx.RequestError:
        return {"error": "Cannot reach the DocuMind API. Please check that the backend is running."}


def _render_sources(sources: list[dict[str, Any]]) -> None:
    """Render retrieved citation metadata inside expandable UI sections."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for index, source in enumerate(sources, start=1):
            st.markdown(
                f"**[{index}] {source['file']}** — Page {source['page']} "
                f"*(score: {source['score']:.3f})*"
            )
            st.caption(source["snippet"])


def main() -> None:
    """Render the DocuMind Streamlit application."""
    st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")
    st.title("DocuMind")
    st.caption("Upload PDFs and ask questions with grounded page-level citations.")

    st.info(
        "Don't upload confidential documents. Files are sent to Google's Gemini API "
        "for processing, and are deleted after a few hours."
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # ------------------------------------------------------------------
    # Sidebar: uploads, document list, delete buttons, document filter
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Your Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("Upload & Index", disabled=not uploaded_files, use_container_width=True):
            _upload_and_poll(uploaded_files)
            st.rerun()

        feedback = st.session_state.pop("ingest_feedback", None)
        if feedback:
            if feedback["type"] == "success":
                st.success(feedback["message"])
            else:
                st.error(feedback["message"])
            for warning in feedback.get("warnings", []):
                st.warning(warning)

        st.divider()
        documents = _fetch_documents()
        doc_names = [doc["filename"] for doc in documents]

        if not documents:
            st.caption("No documents uploaded in this session yet.")
        else:
            for doc in documents:
                col_name, col_del = st.columns([4, 1])
                col_name.markdown(
                    f"**{doc['filename']}**  \n`{doc['chunk_count']} chunk(s)`"
                )
                if col_del.button("🗑️", key=f"del_{doc['filename']}", help=f"Delete {doc['filename']}"):
                    _delete_document(doc["filename"])
                    st.rerun()

        st.divider()
        selected_docs = st.multiselect(
            "Restrict questions to documents",
            options=doc_names,
            placeholder="All uploaded documents",
        )

    # ------------------------------------------------------------------
    # Main area: chat history and question input
    # ------------------------------------------------------------------
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                if message["content"].strip() == NOT_FOUND_TEXT:
                    st.caption("Try rephrasing your question or uploading a document that covers it.")
                _render_sources(message.get("sources", []))

    question = st.chat_input("Ask a question about your uploaded PDFs...")
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents..."):
                result = _ask_backend(question, selected_docs)

            if "error" in result:
                st.error(result["error"])
                st.session_state["messages"].append(
                    {"role": "assistant", "content": result["error"], "sources": []}
                )
            else:
                answer = result.get("answer", NOT_FOUND_TEXT)
                sources = result.get("sources", [])
                st.markdown(answer)
                if answer.strip() == NOT_FOUND_TEXT:
                    st.caption("Try rephrasing your question or uploading a document that covers it.")
                _render_sources(sources)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )


if __name__ == "__main__":
    main()
