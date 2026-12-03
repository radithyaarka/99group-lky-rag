"""FastAPI app: one page, one JSON endpoint, plus the corpus for browsing."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from .models import Answer, AskRequest, Stats
from .service import ChatService

BASE_DIR = Path(__file__).resolve().parents[2]
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(
    title="What Would Lee Kuan Yew Do?",
    version="1.0.0",
    description="Answers grounded in transcripts of Lee Kuan Yew's speeches, 1959-1995.",
)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
service = ChatService()


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    stats = service.stats()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "stats": stats,
            "documents": sorted(service.retriever.documents.values(), key=lambda d: d.date, reverse=True),
        },
    )


@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok", **service.stats().model_dump()}


@app.get("/api/stats", response_model=Stats)
def stats() -> Stats:
    return service.stats()


@app.get("/api/documents")
def documents() -> dict[str, object]:
    rows = sorted(service.retriever.documents.values(), key=lambda d: d.date)
    return {"documents": [doc.__dict__ for doc in rows]}


@app.get("/api/passages")
def passages(q: str = Query(min_length=2), limit: int = Query(default=5, ge=1, le=20)) -> dict[str, object]:
    """Retrieval without an answer, so a reader can inspect what the bot would use."""
    hits = service.retriever.search(q, limit=limit)
    return {
        "query": q,
        "passages": [
            {**hit.citation(), "score": hit.score, "text": hit.text} for hit in hits
        ],
    }


@app.get("/api/speech/{doc_id}")
def speech(doc_id: str) -> dict[str, str]:
    doc = service.retriever.documents.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="unknown speech")
    return {"id": doc.id, "title": doc.title, "date": doc.date, "kind": doc.kind, "source_url": doc.source_url}


@app.post("/api/ask", response_model=Answer)
def ask(req: AskRequest) -> Answer:
    return service.ask(req)
