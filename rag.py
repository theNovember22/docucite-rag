"""
DocuCite Core RAG Engine.

Implements a transparent, first-principles Retrieval-Augmented Generation (RAG)
pipeline using:
- pypdf for page-by-page PDF text extraction
- Sliding-window character chunking with overlap
- SentenceTransformer (all-MiniLM-L6-v2) for local L2-normalized embeddings
- FAISS IndexFlatIP for exact cosine similarity search
- Groq (llama-3.1-8b-instant) with temperature=0.0 and a 3-layer hallucination guardrail
"""

import os
import re
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

REFUSAL_MESSAGE = "I cannot answer this based on the indexed documents."


class DocuCiteRAG:
    """In-memory RAG engine with exact cosine retrieval and strict citation guardrails."""

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 80,
        similarity_threshold: float = 0.30,
        model_name: str = "llama-3.1-8b-instant",
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY is missing or unset. "
                "Create a .env file from .env.example and set your Groq API key."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.similarity_threshold = similarity_threshold
        self.model_name = os.getenv("GROQ_MODEL", model_name)

        # Load local embedding model (runs cleanly on CPU / Apple Silicon without CUDA)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.groq_client = Groq(api_key=api_key)

        # In-memory document store and vector index
        self.chunks: list[dict] = []
        self.ingested_sources: set[str] = set()
        self.index: faiss.IndexFlatIP | None = None

    def chunk_text(self, text: str, source: str, page_num: int) -> list[dict]:
        """Split page text into overlapping sliding-window chunks with metadata."""
        # Collapse excessive whitespace/newlines from PDF extraction into single spaces
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []

        step = self.chunk_size - self.overlap
        chunks: list[dict] = []

        for start in range(0, len(cleaned), step):
            segment = cleaned[start : start + self.chunk_size].strip()
            if not segment:
                continue
            chunks.append(
                {
                    "chunk_id": -1,  # Assigned globally during ingestion
                    "text": segment,
                    "source": source,
                    "page": page_num,
                }
            )
            # Stop once the window reaches the end of the text
            if start + self.chunk_size >= len(cleaned):
                break

        return chunks

    def ingest_pdf(self, pdf_path: str, force: bool = False) -> dict:
        """Extract text from a PDF, chunk it, embed in a batch, and add to FAISS."""
        path = Path(pdf_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Invalid file type '{path.suffix}'. Only .pdf files are supported.")

        source_name = path.name
        if source_name in self.ingested_sources and not force:
            raise ValueError(
                f"Document '{source_name}' is already indexed. "
                "Reset the index or pass force=True to re-ingest."
            )

        reader = PdfReader(str(path))
        total_pages = len(reader.pages)
        new_chunks: list[dict] = []

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            if not raw_text.strip():
                continue
            page_chunks = self.chunk_text(raw_text, source=source_name, page_num=page_num)
            new_chunks.extend(page_chunks)

        if not new_chunks:
            self.ingested_sources.add(source_name)
            return {
                "source": source_name,
                "pages_processed": total_pages,
                "chunks_added": 0,
                "total_chunks": len(self.chunks),
            }

        # Assign sequential global chunk IDs
        start_id = len(self.chunks)
        for offset, chunk in enumerate(new_chunks):
            chunk["chunk_id"] = start_id + offset

        # Batch-encode L2-normalized embeddings so Inner Product == Cosine Similarity
        texts = [c["text"] for c in new_chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if self.index is None:
            embedding_dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(embedding_dim)

        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        self.ingested_sources.add(source_name)

        return {
            "source": source_name,
            "pages_processed": total_pages,
            "chunks_added": len(new_chunks),
            "total_chunks": len(self.chunks),
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top-k chunks ranked by descending cosine similarity."""
        if self.index is None or not self.chunks or not query.strip():
            return []

        k = min(max(1, top_k), len(self.chunks))
        q_vec = self.embedder.encode([query], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype=np.float32)

        scores, indices = self.index.search(q_vec, k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "score": float(score),
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                }
            )

        results.sort(key=lambda item: item["score"], reverse=True)
        return results

    def ask(self, query: str, top_k: int = 3) -> dict:
        """Answer a query strictly from indexed chunks using a 3-layer guardrail."""
        hits = self.retrieve(query, top_k=top_k)

        # Layer 1: Pre-LLM similarity threshold gate
        relevant = [h for h in hits if h["score"] >= self.similarity_threshold]
        if not relevant:
            return {
                "answer": REFUSAL_MESSAGE,
                "grounded": False,
                "citations": [],
                "top_score": round(hits[0]["score"], 4) if hits else 0.0,
            }

        # Build numbered context blocks for inline citation mapping
        context_blocks = [
            f"[{i}] (Source: {h['source']}, Page: {h['page']}, Score: {h['score']:.4f})\n{h['text']}"
            for i, h in enumerate(relevant, start=1)
        ]
        context_str = "\n\n".join(context_blocks)

        system_prompt = (
            "You are DocuCite, a strict document-grounded question-answering assistant.\n"
            "Rules:\n"
            "1. Answer ONLY using the provided context blocks.\n"
            "2. Cite every factual claim inline using the block numbers, e.g., [1], [2].\n"
            f"3. If the context does not contain enough information to answer accurately, "
            f'respond with exactly: "{REFUSAL_MESSAGE}"\n'
            "4. Never invent facts, use outside knowledge, or extrapolate beyond the text."
        )

        user_prompt = f"Context:\n{context_str}\n\nQuestion: {query}\n\nAnswer:"

        # Layer 2: Strict system prompt + deterministic temperature=0.0
        completion = self.groq_client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        answer_text = (completion.choices[0].message.content or "").strip()
        if not answer_text:
            answer_text = REFUSAL_MESSAGE

        is_grounded = REFUSAL_MESSAGE not in answer_text

        # Layer 3: Structured page-level citations
        citations = [
            {
                "ref": i,
                "source": h["source"],
                "page": h["page"],
                "score": round(h["score"], 4),
            }
            for i, h in enumerate(relevant, start=1)
        ]

        return {
            "answer": answer_text,
            "grounded": is_grounded,
            "citations": citations,
            "top_score": round(relevant[0]["score"], 4),
        }

    def reset(self) -> None:
        """Clear all indexed chunks, sources, and the FAISS index."""
        self.chunks.clear()
        self.ingested_sources.clear()
        self.index = None
