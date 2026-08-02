import os
import uuid
import shutil
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document as DocxDocument
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="RAG Document Q&A System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
CHROMA_DIR = "chroma_db"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# --- Vector store setup ---
# Uses ChromaDB's bundled ONNX MiniLM embedder — no torch/GPU needed.
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
embedding_fn = embedding_functions.DefaultEmbeddingFunction()
collection = chroma_client.get_or_create_collection(
    name="documents",
    embedding_function=embedding_fn,
)

# --- Groq client for generation ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

GROQ_MODEL = "llama-3.3-70b-versatile"


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Simple sliding-window chunker on characters, snapped to sentence-ish boundaries."""
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
    return [c for c in chunks if c]


def extract_pdf_text(path: str) -> List[dict]:
    """Extract text per page from a PDF."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": i + 1, "text": text})
    return pages


def extract_docx_text(path: str) -> List[dict]:
    """Word docs have no fixed 'page' concept, so we group paragraphs into
    pseudo-pages of ~3000 characters — enough to keep citations meaningfully
    scoped without claiming a page number Word never rendered."""
    doc = DocxDocument(path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return _split_into_pseudo_pages(full_text)


def extract_txt_text(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        full_text = f.read()
    return _split_into_pseudo_pages(full_text)


def _split_into_pseudo_pages(text: str, page_size: int = 3000) -> List[dict]:
    text = text.strip()
    if not text:
        return []
    pages = []
    for i in range(0, len(text), page_size):
        pages.append({"page": (i // page_size) + 1, "text": text[i:i + page_size]})
    return pages


SUPPORTED_EXTENSIONS = {
    ".pdf": extract_pdf_text,
    ".docx": extract_docx_text,
    ".txt": extract_txt_text,
}


def extract_document_text(path: str, filename: str) -> List[dict]:
    ext = os.path.splitext(filename.lower())[1]
    extractor = SUPPORTED_EXTENSIONS.get(ext)
    if not extractor:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Supported: PDF, DOCX, TXT.")
    return extractor(path)


class ChatTurn(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4
    document_id: str | None = None  # optionally scope to one doc
    history: List[ChatTurn] = []  # prior turns in this conversation, oldest first


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Supported: PDF, DOCX, TXT.")

    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}{ext}")
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    pages = extract_document_text(save_path, file.filename)
    if not pages:
        raise HTTPException(400, "Could not extract any text from this file (it may be empty, or a scanned/image-only PDF).")

    ids, docs, metadatas = [], [], []
    for page in pages:
        page_chunks = chunk_text(page["text"])
        for idx, chunk in enumerate(page_chunks):
            ids.append(f"{doc_id}_p{page['page']}_c{idx}")
            docs.append(chunk)
            metadatas.append({
                "document_id": doc_id,
                "filename": file.filename,
                "page": page["page"],
            })

    if docs:
        collection.add(ids=ids, documents=docs, metadatas=metadatas)

    return {
        "document_id": doc_id,
        "filename": file.filename,
        "pages": len(pages),
        "chunks_indexed": len(docs),
    }


@app.get("/documents")
async def list_documents():
    """List distinct documents currently indexed."""
    all_items = collection.get(include=["metadatas"])
    seen = {}
    for meta in all_items.get("metadatas", []):
        doc_id = meta["document_id"]
        if doc_id not in seen:
            seen[doc_id] = {"document_id": doc_id, "filename": meta["filename"], "chunks": 0}
        seen[doc_id]["chunks"] += 1
    return list(seen.values())


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    collection.delete(where={"document_id": document_id})
    for ext in SUPPORTED_EXTENSIONS:
        path = os.path.join(UPLOAD_DIR, f"{document_id}{ext}")
        if os.path.exists(path):
            os.remove(path)
    return {"deleted": document_id}


SYSTEM_PROMPT = (
    "You are a precise research assistant. Answer the user's question using ONLY the "
    "provided source excerpts and the conversation history. Cite sources inline using "
    "[Source N] notation matching the excerpt numbers. If the answer isn't in the sources, "
    "say so clearly — do not make anything up. Use the conversation history only to "
    "understand follow-up questions (e.g. 'what about the second one'), never as a source "
    "of facts by itself."
)


def build_retrieval_query(question: str, history: List[ChatTurn]) -> str:
    """Folds the most recent user turn into the retrieval query so follow-up
    questions ('what about the second point?') still retrieve relevant chunks,
    since a pronoun-only question embeds poorly on its own."""
    if not history:
        return question
    last_user_turns = [h.content for h in history if h.role == "user"][-1:]
    return " ".join(last_user_turns + [question])


def retrieve_sources(question: str, history: List[ChatTurn], top_k: int, document_id: str | None):
    where_filter = {"document_id": document_id} if document_id else None
    retrieval_query = build_retrieval_query(question, history)

    results = collection.query(
        query_texts=[retrieval_query],
        n_results=top_k,
        where=where_filter,
    )
    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    context_blocks = []
    sources = []
    for i, (doc, meta) in enumerate(zip(docs, metadatas)):
        context_blocks.append(f"[Source {i+1} | {meta['filename']} p.{meta['page']}]\n{doc}")
        sources.append({
            "source_number": i + 1,
            "filename": meta["filename"],
            "page": meta["page"],
            "excerpt": doc[:250] + ("..." if len(doc) > 250 else ""),
        })
    return sources, "\n\n".join(context_blocks)


def build_messages(question: str, history: List[ChatTurn], context: str) -> list:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:
        messages.append({"role": turn.role, "content": turn.content})
    user_prompt = f"Sources:\n{context}\n\nQuestion: {question}\n\nAnswer with inline [Source N] citations:"
    messages.append({"role": "user", "content": user_prompt})
    return messages


@app.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    if not groq_client:
        raise HTTPException(500, "GROQ_API_KEY not set on the server.")

    sources, context = retrieve_sources(req.question, req.history, req.top_k, req.document_id)
    if not sources:
        return QueryResponse(answer="No indexed documents match this query yet. Upload a document first.", sources=[])

    messages = build_messages(req.question, req.history, context)
    completion = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=800,
    )
    answer = completion.choices[0].message.content
    return QueryResponse(answer=answer, sources=sources)


@app.post("/query/stream")
async def query_documents_stream(req: QueryRequest):
    """Same as /query but streams the answer token-by-token as Server-Sent Events.
    Sends one 'sources' event first (so the UI can render citation data immediately),
    then repeated 'token' events, then a final 'done' event."""
    if not groq_client:
        raise HTTPException(500, "GROQ_API_KEY not set on the server.")

    sources, context = retrieve_sources(req.question, req.history, req.top_k, req.document_id)

    async def event_stream():
        import json

        if not sources:
            payload = json.dumps({"sources": []})
            yield f"event: sources\ndata: {payload}\n\n"
            msg = "No indexed documents match this query yet. Upload a document first."
            yield f"event: token\ndata: {json.dumps({'text': msg})}\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        yield f"event: sources\ndata: {json.dumps({'sources': sources})}\n\n"

        messages = build_messages(req.question, req.history, context)
        stream = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=800,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"event: token\ndata: {json.dumps({'text': delta})}\n\n"

        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "ok", "groq_configured": groq_client is not None}
