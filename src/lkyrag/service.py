"""The retrieval-augmented answering service.

The generated mode is bounded by the same evidence the extractive mode returns:
the model only sees retrieved passages, and its output is checked for content
words that do not occur in them. That check is deliberately crude -- it catches
a model inventing names and institutions, which is the failure that matters for
a historical archive, without needing a second model to judge the first.
"""

from __future__ import annotations

from collections import Counter

from . import llm
from .answer import build_extractive
from .models import Answer, AskRequest, Evidence, Stats
from .retrieval import Retriever, get_retriever, tokenize

# Below this share of in-evidence content words, a generated answer is treated as
# ungrounded and the extractive answer is served instead.
MIN_GROUNDED_SHARE = 0.62


class ChatService:
    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or get_retriever()

    def ask(self, req: AskRequest) -> Answer:
        passages = self.retriever.search(req.question, limit=req.limit)
        answer = build_extractive(req.question, passages, req.limit, retriever=self.retriever)

        if req.mode != "generated":
            return answer
        if not llm.llm_available():
            answer.note = "No API key configured, so the extractive answer is shown."
            return answer
        if not answer.evidence:
            return answer

        composed = llm.compose_answer(
            req.question,
            [(item.date, item.title, item.quote) for item in answer.evidence],
        )
        if not composed:
            answer.note = "The model call failed, so the extractive answer is shown."
            return answer

        share = grounded_share(composed, answer.evidence, self.retriever)
        if share < MIN_GROUNDED_SHARE:
            answer.note = (
                f"The model's answer was only {share:.0%} grounded in the retrieved passages, "
                "so the extractive answer is shown instead."
            )
            return answer

        return Answer(
            question=req.question,
            answer=composed,
            mode="generated",
            grounded=True,
            confidence=answer.confidence,
            evidence=answer.evidence,
            model=llm.model_name(),
        )

    def stats(self) -> Stats:
        documents = list(self.retriever.documents.values())
        years = sorted(int(doc.date[:4]) for doc in documents)
        kinds = Counter(doc.kind for doc in documents)
        return Stats(
            documents=len(documents),
            chunks=len(self.retriever.chunk_ids),
            words=sum(doc.word_count for doc in documents),
            first_year=years[0] if years else 0,
            last_year=years[-1] if years else 0,
            kinds=dict(kinds),
            llm_available=llm.llm_available(),
        )


def grounded_share(text: str, evidence: list[Evidence], retriever=None) -> float:
    """Share of the answer's content words that appear in the retrieved evidence.

    Function words are dropped by the tokenizer, so what remains is the part of
    the answer that makes factual claims: names, numbers, institutions, verbs.

    With a retriever, each word is weighted by its inverse document frequency,
    for the same reason the coverage check does it: an invented institution is a
    rare word, so missing it should cost far more than missing a common one.
    """
    answer_terms = set(tokenize(text))
    if not answer_terms:
        return 1.0

    evidence_terms: set[str] = set()
    for item in evidence:
        evidence_terms.update(tokenize(f"{item.title} {item.quote}"))

    total = 0.0
    supported = 0.0
    for term in answer_terms:
        weight = retriever.idf(term) if retriever is not None else 1.0
        total += weight
        if term in evidence_terms:
            supported += weight
    return supported / total if total else 1.0
