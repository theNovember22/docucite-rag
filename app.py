"""
DocuCite FastAPI Service.

Exposes REST endpoints for PDF ingestion (local path or multipart upload),
grounded question answering with page-level citations, health checks, and
in-memory index reset.
"""

import os
import re
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag import DocuCiteRAG

DATA_DIR = Path("data")
os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(
    title="DocuCite RAG API",
    description="Document-grounded Q&A API with exact page-level citations and hallucination guardrails.",
    version="1.0.0",
)

# Initialize a single RAG engine instance at startup
try:
    rag = DocuCiteRAG()
except Exception as exc:
    raise RuntimeError(f"Failed to initialize DocuCiteRAG at startup: {exc}") from exc


# ---------------------------------------------------------------------------
# Pydantic v2 Request / Response Schemas
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    pdf_path: str = Field(..., min_length=1, description="Path to a local PDF file.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve (1-10).")


class Citation(BaseModel):
    ref: int
    source: str
    page: int
    score: float


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[Citation]
    top_score: float


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check() -> dict:
    """Return service status, indexed chunk count, and ingested source filenames."""
    return {
        "status": "ok",
        "indexed_chunks": len(rag.chunks),
        "sources": sorted(list(rag.ingested_sources)),
    }


@app.post("/ingest")
def ingest_by_path(payload: IngestRequest) -> dict:
    """Ingest a PDF from a local filesystem path."""
    path = Path(payload.pdf_path)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {payload.pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    try:
        return rag.ingest_pdf(str(path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/ingest-upload")
def ingest_upload(file: UploadFile = File(...)) -> dict:
    """Upload a PDF via multipart form-data, save it under data/, and index it."""
    raw_name = os.path.basename(file.filename or "")
    if not raw_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Uploaded file must have a .pdf extension.")

    # Sanitize filename to avoid path traversal or awkward characters
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    dest_path = DATA_DIR / safe_name

    try:
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return rag.ingest_pdf(str(dest_path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload ingestion failed: {exc}") from exc
    finally:
        file.file.close()


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    """Answer a question strictly from the indexed documents with citations."""
    if not rag.chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents have been indexed yet. Ingest a PDF first via /ingest or /ingest-upload.",
        )

    try:
        result = rag.ask(payload.question, top_k=payload.top_k)
        return AskResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {exc}") from exc


@app.post("/reset")
def reset_index() -> dict:
    """Clear the in-memory FAISS index and chunk store."""
    rag.reset()
    return {"status": "reset", "indexed_chunks": 0, "sources": []}
