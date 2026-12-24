# DocuCite RAG API

**DocuCite** is a lightweight, transparent, production-style Retrieval-Augmented Generation (RAG) REST API built with FastAPI, FAISS, Sentence-Transformers, and Groq. It lets users ingest PDF documents and ask natural-language questions that are answered **strictly** from the indexed documents, complete with exact source and page-level citations and explicit hallucination guardrails.

Every component—text extraction, sliding-window chunking, L2-normalized embedding, exact cosine similarity search, threshold gating, and prompt assembly—is implemented directly from first principles without heavy orchestration frameworks.

---

## 1. Overview & Problem Statement

Vanilla LLMs suffer from two major limitations when applied to private or domain-specific documents:
1. **Hallucinations:** When asked about information not in their training data (or ambiguous queries), models tend to fabricate plausible-sounding but false answers.
2. **Stale / Missing Context:** Pretrained weights cannot know about internal PDFs, recent reports, or custom knowledge bases.

**DocuCite** solves this by grounding every response in retrieved PDF passages, enforcing a strict similarity threshold before calling the LLM, and requiring inline `[ref]` citations mapped to exact `(source, page, score)` metadata.

---

## 2. Architecture Pipeline

```text
PDF
  │
  ▼
pypdf (Page-by-page text extraction with 1-indexed page numbers)
  │
  ▼
Sliding-Window Chunking (chunk_size=500, overlap=80)
  │
  ▼
all-MiniLM-L6-v2 Embeddings (384-dim, L2-normalized float32)
  │
  ▼
FAISS IndexFlatIP (Exact Inner Product == Cosine Similarity)
  │
  ▼
Cosine Threshold Gate (score >= 0.30) ──[No hits pass]──▶ Early Refusal (0 LLM calls)
  │
  │ [Hits pass]
  ▼
Groq Llama 3.1 (llama-3.1-8b-instant, temperature=0.0, strict system prompt)
  │
  ▼
Cited JSON Response (answer, grounded, citations[], top_score)
```

---

## 3. Key Engineering Decisions

### Sliding-Window Chunking (`chunk_size=500`, `overlap=80`)
- **Context preservation vs. embedding dilution:** A 500-character window keeps chunks focused on a single idea so the 384-dimensional embedding vector isn't diluted by unrelated topics.
- **Boundary continuity:** An 80-character overlap (`step = 420`) ensures sentences or key phrases split across chunk boundaries remain searchable in at least one chunk.

### FAISS `IndexFlatIP` + L2-Normalized Embeddings
- Normalizing embeddings to unit length (`normalize_embeddings=True`) means the inner product ($\mathbf{a} \cdot \mathbf{b}$) equals the **exact cosine similarity** ($\cos \theta$).
- `IndexFlatIP` performs exact brute-force search with zero external database infrastructure, zero network latency, and deterministic results—ideal for local execution on macOS Apple Silicon (M3) without CUDA.

### 3-Layer Hallucination Guardrail
1. **Layer 1 — Pre-LLM Similarity Threshold Gate (`0.30`):** If no retrieved chunk meets `similarity_threshold`, DocuCite immediately returns `"I cannot answer this based on the indexed documents."` without calling the LLM—saving cost/latency and eliminating out-of-domain hallucinations.
2. **Layer 2 — Strict System Prompt + `temperature=0.0`:** When chunks pass the gate, the LLM is instructed to answer *only* from the numbered context blocks, cite every claim inline (`[1]`, `[2]`), and refuse if the context is insufficient. `temperature=0.0` makes generation deterministic.
3. **Layer 3 — Structured Page-Level Citations:** Every response returns `grounded: bool`, `top_score: float`, and `citations: [{ref, source, page, score}]` so callers can audit every claim back to the exact PDF page.

---

## 4. Quickstart Setup

### Prerequisites
- Python 3.10+
- A Groq API key ([console.groq.com](https://console.groq.com))

### Installation

```bash
cd docucite-rag

# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

### Run the API Server

```bash
uvicorn app:app --reload
```

Open the interactive Swagger UI at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Run the Personal PDF Chatbot (Streamlit UI)

```bash
streamlit run ui.py
```

Open the chatbot UI at: [http://localhost:8501](http://localhost:8501) (includes a sidebar button to open the Swagger API Docs at `/docs` when the FastAPI server is running).

---

## 5. Deploying to GitHub & Cloud

### Push to GitHub
```bash
cd docucite-rag
git remote add origin https://github.com/theNovember22/docucite-rag.git
git push -u origin main
```

### Deployment Notes (Streamlit & Vercel)
- **Streamlit Chatbot (`ui.py`):** Streamlit uses persistent WebSockets, so it is best deployed on **Streamlit Community Cloud** (free, connects directly to your GitHub repo) or Render/Railway. Set `GROQ_API_KEY` (and `GROQ_MODEL` if needed) in the platform's secrets/environment variables.
- **Vercel (`app.py`):** Standard Vercel Python Serverless Functions have a 250 MB uncompressed bundle limit, which `torch` + `sentence-transformers` + `faiss-cpu` exceeds. To host on Vercel, either use a lightweight API-only embedding provider or deploy with a container/larger function configuration.

---

## 5. API Usage Examples

### Health Check
```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

### Ingest a PDF via Multipart Upload (Recommended)
```bash
curl -s -X POST http://127.0.0.1:8000/ingest-upload \
  -F "file=@data/sample.pdf" | python3 -m json.tool
```

### Ingest a PDF by Local Path
```bash
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"pdf_path": "data/sample.pdf"}' | python3 -m json.tool
```

### Ask a Question
```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of this document?", "top_k": 3}' | python3 -m json.tool
```

### Reset the In-Memory Index
```bash
curl -s -X POST http://127.0.0.1:8000/reset | python3 -m json.tool
```

---

## 6. Automated Evaluation

Run the evaluation suite against any PDF (defaults to `data/sample.pdf`):

```bash
python3 test_eval.py data/sample.pdf
```

The script tests both **in-context** questions (verifying `grounded == True` and non-empty `citations`) and **out-of-context** questions (verifying `grounded == False` and explicit refusal).

---

## 7. Future Improvements

- **Hybrid Search (BM25 + Dense):** Combine lexical BM25 keyword matching with dense cosine similarity via Reciprocal Rank Fusion (RRF) for exact-match acronyms, IDs, and numbers.
- **Persistent Index Storage:** Serialize the FAISS index (`faiss.write_index`) and chunk metadata (`json`/`sqlite`) to disk so indexed documents survive server restarts.
- **Cross-Encoder Reranking:** Re-score top-k candidates with a lightweight cross-encoder (e.g., `ms-marco-MiniLM-L-6-v2`) before passing context to the LLM.
- **Streaming Responses:** Support Server-Sent Events (SSE) on `/ask` for real-time token streaming.
