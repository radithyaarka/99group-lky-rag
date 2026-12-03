"""Request and response models for the chatbot API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["extractive", "generated"]


class Turn(BaseModel):
    """One earlier exchange, so a follow-up ("what about in 1980?") has a referent."""

    question: str = Field(max_length=500)
    answer: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    limit: int = Field(
        default=8,
        ge=1,
        le=20,
        description=(
            "Passages to retrieve. 8 rather than 5 because the model stitches its answer "
            "from whatever it is given: with five it joined two unrelated quotations into "
            "one paragraph that read as a single argument."
        ),
    )
    mode: Mode = Field(
        default="generated",
        description=(
            "'generated' lets a model answer in Lee Kuan Yew's voice from the retrieved "
            "passages; it needs an API key and falls back to 'extractive' without one. "
            "'extractive' quotes his own sentences and needs nothing."
        ),
    )
    history: list[Turn] = Field(
        default_factory=list,
        max_length=6,
        description="Earlier turns, oldest first, used only to resolve references in the question.",
    )


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    date: str
    kind: str
    source_url: str


class Evidence(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    date: str
    score: float
    quote: str
    citation: Citation


class Answer(BaseModel):
    question: str
    answer: str
    mode: Mode
    grounded: bool = Field(
        description="False when retrieval found nothing relevant enough; the answer then says so."
    )
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[Evidence]
    model: str | None = None
    note: str | None = None


class Stats(BaseModel):
    documents: int
    chunks: int
    words: int
    first_year: int
    last_year: int
    kinds: dict[str, int]
    llm_available: bool
    model: str | None = None
