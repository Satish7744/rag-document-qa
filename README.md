# Archive — RAG Document Q&A System

Ask questions about your PDFs and get answers grounded in the actual source
text, with inline citations you can click to see the exact excerpt and page.

## How it works

```
Upload file (PDF/DOCX/TXT) → Extract text (per page, or ~3000-char pseudo-pages for DOCX/TXT)
            →  Chunk (800 chars, 150 overlap)
            →  Embed each chunk (ChromaDB's built-in MiniLM ONNX model)
            →  Store in ChromaDB (local vector store)

Ask question → Fold in last question from history (for follow-ups) → Embed → Retrieve top-k chunks
             → Groq (Llama 3.3 70B) streams an answer citing [Source N], using full conversation history
             → Frontend renders tokens live + citations as clickable footnote tabs
```

## Stack

| Layer       | Choice                                   | Why                                  |
|-------------|-------------------------------------------|---------------------------------------|
| Backend     | FastAPI                                   | Matches your other projects           |
| Embeddings  | ChromaDB's default ONNX MiniLM-L6-v2      | Free, local, no GPU/torch needed       |
| Vector DB   | ChromaDB (persistent, local)              | Zero setup, swappable for Pinecone later |
| LLM         | Groq — `llama-3.3-70b-versatile`          | Same provider as CampusPulse/ProjectLens |
| Frontend    | React + Vite                              | Matches your stack                    |

## Setup

### 1. Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and add your GROQ_API_KEY (free at console.groq.com)

uvicorn app.main:app --reload --port 8000
```

First run will download a small (~90MB) embedding model automatically —
needs internet access once, then it's cached locally.

Backend runs at `http://localhost:8000`. Docs at `http://localhost:8000/docs`.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Runs at `http://localhost:5173`.

## API Endpoints

- `POST /upload` — upload a PDF, DOCX, or TXT file, returns document_id + chunk count
- `GET /documents` — list indexed documents
- `DELETE /documents/{id}` — remove a document and its chunks
- `POST /query` — `{"question": "...", "top_k": 4, "history": [...]}` → full answer + cited sources (non-streaming)
- `POST /query/stream` — same input, streams the answer as Server-Sent Events (`sources` → `token`×N → `done`)
- `GET /health` — check server + Groq key status

## Features added after the MVP

### Multi-format support
`/upload` now accepts `.pdf`, `.docx`, and `.txt`. PDFs keep real page numbers;
DOCX/TXT files (which have no fixed page concept) are split into ~3000-character
"pseudo-pages" so citations still point to a meaningfully-scoped chunk of the
original file instead of claiming a page number that was never rendered.

### Conversation memory
`/query` and `/query/stream` accept a `history` array of prior `{role, content}`
turns. Two things happen with it:
- The most recent user question gets folded into the **retrieval** query text,
  so a pronoun-heavy follow-up ("what about the second point?") still embeds
  close to the right chunks — a bare pronoun embeds poorly on its own.
- The full history is passed to the LLM as actual conversation turns, so it
  can resolve references naturally, while the system prompt still restricts
  it to answering from retrieved sources, not from memory of earlier claims.

### Streaming responses
`/query/stream` returns Server-Sent Events instead of one blocking JSON
response: a `sources` event first (so citations are known immediately), then
repeated `token` events as the model generates, then `done`. The frontend
parses this with a raw `fetch` + `ReadableStream` reader (not `EventSource`,
since `EventSource` can't send a POST body) and appends tokens to the
in-progress answer live, with a blinking cursor while streaming.

### Evaluation harness (`evaluate.py`)
A standalone script that measures two things separately, since they're
different failure modes in a RAG system:
- **Retrieval hit-rate** — did the retrieved chunks actually include the page
  where the true answer lives? (measures the embedding/search step)
- **Citation presence** and **keyword grounding** — did the generated answer
  actually cite a source and mention the expected facts? (measures the
  generation step)

Usage:
```bash
# 1. Upload your test document(s) via the running API or the UI
# 2. Fill in eval_dataset.json with question/expected_page/expected_keywords
# 3. Run:
python evaluate.py
```
Outputs a hit-rate percentage plus a per-question breakdown, and saves full
results to `eval_results.json`. This is what turns "I built a RAG system"
into "my RAG system hits 90% retrieval accuracy on a 20-question labeled set"
— the second is the sentence an interviewer actually wants to hear, and it
pairs naturally with the Cohen's kappa evaluation approach from your capstone.

## What to highlight in interviews

- **Chunking strategy**: sliding window with overlap to avoid splitting answers across chunk boundaries
- **Grounded generation**: system prompt forces the model to only use retrieved context and say when it doesn't know — reduces hallucination, a key RAG evaluation point
- **Citation traceability**: every claim in the answer maps back to a specific page in a specific file, not just "trust me"
- **Local-first embeddings**: no per-query embedding API cost, keeps the app cheap to run and demo
- **Swappable vector store**: ChromaDB → Pinecone/Weaviate is a config change, not a rewrite, since the interface (add/query) is abstracted
- **Retrieval vs. generation as separate failure modes**: the eval harness measures them independently, which shows you understand *where* a RAG system actually breaks, not just whether the final answer "looks right"

## Possible extensions (good "what would you add next" answers)

- Re-ranking retrieved chunks with a cross-encoder before generation
- OCR support for scanned/image-only PDFs
- LLM-as-judge scoring in the eval harness, instead of keyword matching, for more nuanced correctness checks
- Multi-user auth so documents are scoped per user, not global

