"""
DocuCite Personal PDF Chatbot (Streamlit UI).

Provides a clean chat interface over the DocuCiteRAG engine where users can
upload a PDF, index it locally with FAISS + all-MiniLM-L6-v2, and ask
questions with exact page-level citations and hallucination guardrails.
"""

import os
import re
from pathlib import Path

import streamlit as st

from rag import DocuCiteRAG

DATA_DIR = Path("data")
os.makedirs(DATA_DIR, exist_ok=True)

st.set_page_config(
    page_title="DocuCite — Personal PDF Chatbot",
    page_icon="📄",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading DocuCite embedding model...")
def get_rag_engine() -> DocuCiteRAG:
    """Initialize and cache a single DocuCiteRAG instance across reruns."""
    return DocuCiteRAG()


try:
    rag = get_rag_engine()
except Exception as exc:
    st.error(f"Failed to initialize DocuCiteRAG: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Sidebar: PDF Upload, Index Status, and Reset
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Document Controls")
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

    if uploaded_file is not None and st.button("Index PDF", type="primary", use_container_width=True):
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(uploaded_file.name))
        dest_path = DATA_DIR / safe_name
        dest_path.write_bytes(uploaded_file.getbuffer())

        with st.spinner(f"Indexing {safe_name}..."):
            try:
                summary = rag.ingest_pdf(str(dest_path))
                st.success(
                    f"Indexed **{summary['source']}** "
                    f"({summary['pages_processed']} pages, {summary['chunks_added']} chunks)."
                )
            except ValueError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.subheader("Indexed Knowledge Base")
    st.metric("Total Chunks", len(rag.chunks))
    if rag.ingested_sources:
        for src in sorted(rag.ingested_sources):
            st.caption(f"• {src}")
    else:
        st.caption("No PDFs indexed yet.")

    if st.button("Reset Index & Chat", use_container_width=True):
        rag.reset()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    api_docs_url = os.getenv("API_DOCS_URL", "http://127.0.0.1:8000/docs")
    st.link_button("Open Swagger API Docs (/docs)", api_docs_url, use_container_width=True)

# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------
st.title("📄 DocuCite — Personal PDF Chatbot")
st.caption(
    "Answers are strictly grounded in your uploaded PDF with page-level citations "
    "and automatic hallucination guardrails."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            status_label = "Grounded" if meta["grounded"] else "Refused (Out of Context)"
            st.caption(f"Status: **{status_label}** | Top similarity: `{meta['top_score']}`")
            if meta["citations"]:
                with st.expander("View Page Citations"):
                    for c in meta["citations"]:
                        st.markdown(
                            f"- **[{c['ref']}]** `{c['source']}` — Page **{c['page']}** "
                            f"(score: `{c['score']}`)"
                        )

if prompt := st.chat_input("Ask a question about your uploaded PDF..."):
    if not rag.chunks:
        st.warning("Please upload and index a PDF in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching document and generating grounded answer..."):
                result = rag.ask(prompt, top_k=3)

            st.markdown(result["answer"])
            status_label = "Grounded" if result["grounded"] else "Refused (Out of Context)"
            st.caption(f"Status: **{status_label}** | Top similarity: `{result['top_score']}`")

            if result["citations"]:
                with st.expander("View Page Citations"):
                    for c in result["citations"]:
                        st.markdown(
                            f"- **[{c['ref']}]** `{c['source']}` — Page **{c['page']}** "
                            f"(score: `{c['score']}`)"
                        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "meta": {
                    "grounded": result["grounded"],
                    "citations": result["citations"],
                    "top_score": result["top_score"],
                },
            }
        )
