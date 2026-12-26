"""FastAPI service. Run: uvicorn app:app --reload"""
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf.errors import PyPdfError

from askdocs.answer import answer_question
from askdocs.documents import chunk_document
from askdocs.embeddings import Encoder
from askdocs.retrieval import HybridIndex

ROOT = Path(__file__).parent
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="AskDocs")
reranker = joblib.load(ROOT / "models" / "reranker.joblib")
# A reranker trained without embeddings has no "encoder" entry and still works.
encoder = Encoder(reranker["encoder"]) if reranker.get("encoder") else None
state = {"chunks": [], "index": None}   # in memory: one user, cleared on restart


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/upload")
def upload(file: UploadFile):
    name = Path(file.filename or "").name
    if not name.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(415, "Upload a PDF, .txt or .md file")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")
    try:
        new = chunk_document(name, data)
        if not new:
            raise ValueError("No readable text found. Scanned PDFs need OCR first.")
        chunks = [c for c in state["chunks"] if c.source != name] + new
        index = HybridIndex([c.text for c in chunks], encoder)
    except (PyPdfError, ValueError) as e:
        raise HTTPException(422, f"Could not read this file: {e}")
    state.update(chunks=chunks, index=index)
    return {"file": name, "chunks_added": len(new), "chunks_total": len(chunks),
            "search": "keywords + embeddings" if encoder else "keywords only"}


@app.post("/ask")
def ask(body: Question):
    if state["index"] is None:
        raise HTTPException(409, "Upload a document first")
    result = answer_question(body.question, state["index"], reranker["model"], reranker["threshold"])
    sources = [{"n": n, "file": state["chunks"][c].source, "page": state["chunks"][c].page,
                "score": round(score, 3), "text": state["chunks"][c].text}
               for n, (c, score) in enumerate(result.pop("hits"), start=1)]
    return {**result, "sources": sources}
