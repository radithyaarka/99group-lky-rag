"""Compose an answer out of retrieved passages.

Two modes, one contract: the answer is built from sentences that exist in the
corpus, and every claim carries the record it came from.

  * extractive (default) selects and stitches Lee Kuan Yew's own sentences. It
    needs no key, cannot hallucinate, and is what the UI shows by default.
  * generated asks a model to phrase the same evidence as prose. The model only
    ever sees the retrieved passages, and the service refuses to return text
    whose content words are not present in them.

Everything here is pure and synchronous so the test suite can run it without a
network or an API key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Answer, Citation, Evidence
from .retrieval import Passage, query_terms, tokenize

# A passage below this score is noise. BM25 scores are unbounded, so the
# threshold is calibrated against the eval set (see eval/results.md) rather than
# picked by feel.
MIN_SCORE = 1.6
# Share of the question's IDF-weighted terms the quoted evidence must cover
# before the answer counts as grounded. This is a safety net behind the
# unseen-term check: it catches a question that is entirely in the corpus's
# vocabulary but still about a combination no speech addresses. Kept low so it
# does not reject good answers, since coverage punishes paraphrases that the
# speaker answered in different words.
MIN_COVERAGE = 0.35
# Evidence must score within this share of the best passage, or it is dropped.
# Listing weakly-related chunks next to a good one makes the good one look weaker.
EVIDENCE_RELATIVE_FLOOR = 0.6
MAX_QUOTE_SENTENCES = 3
MAX_ANSWER_WORDS = 130

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
ABBREVIATIONS = ("Mr", "Mrs", "Ms", "Dr", "St", "No", "Co", "Ltd", "Inc", "etc", "vs", "Jr", "Sr")


@dataclass(frozen=True)
class ScoredSentence:
    text: str
    score: float
    position: int


def split_sentences(text: str) -> list[str]:
    protected = text
    for abbreviation in ABBREVIATIONS:
        protected = re.sub(rf"\b({abbreviation})\.", r"\1<DOT>", protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    return [s.replace("<DOT>", ".").strip() for s in SENTENCE_SPLIT.split(protected) if s.strip()]


def _sentence_score(sentence: str, query_terms: set[str]) -> float:
    terms = tokenize(sentence)
    if not terms:
        return 0.0
    overlap = sum(1 for term in terms if term in query_terms)
    if overlap == 0:
        return 0.0
    # Normalise by length so a long sentence does not win just by being long, but
    # keep a mild preference for substance over a four-word fragment.
    length_factor = min(1.0, len(terms) / 18)
    return (overlap / (len(terms) ** 0.5)) * (0.6 + 0.4 * length_factor)


def select_quote(passage: Passage, query_terms: set[str]) -> tuple[str, float]:
    """Pick the sentences in a passage that actually answer the question.

    A retrieved chunk is ~180 words; quoting all of it buries the answer. Ranking
    happens at the sentence level, and a passage is only worth showing if one of
    its sentences genuinely overlaps the question. Without that check, a chunk can
    rank highly on BM25 while every sentence in it is off-topic, which is how you
    end up quoting a paragraph about identity cards for a question about
    independence.
    """
    sentences = split_sentences(passage.text)
    if not sentences:
        return "", 0.0

    scored = [
        ScoredSentence(text=sentence, score=_sentence_score(sentence, query_terms), position=index)
        for index, sentence in enumerate(sentences)
    ]

    best = max(scored, key=lambda item: item.score)
    if best.score <= 0:
        return "", 0.0

    window = [best]
    # Extend by one neighbour in whichever direction scores better, so a claim and
    # the sentence that supports it stay together. A neighbour is only taken if it
    # is a whole sentence of its own: a fragment that starts mid-thought reads as a
    # non-sequitur in a quotation.
    for _ in range(MAX_QUOTE_SENTENCES - 1):
        left = scored[window[0].position - 1] if window[0].position > 0 else None
        right = scored[window[-1].position + 1] if window[-1].position + 1 < len(scored) else None
        candidates = [
            c
            for c in (left, right)
            if c is not None and c.score > 0 and _is_whole_sentence(c.text)
        ]
        if not candidates:
            break
        chosen = max(candidates, key=lambda c: c.score)
        window = sorted(window + [chosen], key=lambda c: c.position)

    quote = " ".join(item.text for item in window).strip()
    words = quote.split()
    if len(words) > MAX_ANSWER_WORDS:
        quote = " ".join(words[:MAX_ANSWER_WORDS]).rstrip(",;:") + " ..."
    return quote, best.score


def _is_whole_sentence(sentence: str) -> bool:
    """False for the debris a PDF leaves behind: a sentence that never had a start.

    A line that opens lower-case or with an unmatched closing quote is the tail of
    something that began in the previous paragraph. Quoted on its own it looks like
    his sentence started in the middle of a thought.
    """
    stripped = sentence.strip()
    if not stripped:
        return False
    if stripped[0].islower():
        return False
    if stripped[0] in "\"')]}":
        return False
    return True


def _confidence(passages: list[Passage], evidence: list[Evidence]) -> float:
    """A single comparable number in [0, 1], so the UI can show when it is unsure.

    Calibrated on the eval set: the top passage's BM25 score, squashed, plus a
    small bonus when several records agree.
    """
    if not passages:
        return 0.0
    top = max(p.score for p in passages)
    base = top / (top + 4.0)
    agreement = min(1.0, len({e.doc_id for e in evidence}) / 3) * 0.15
    return round(min(0.99, base + agreement), 3)


def _weighted_coverage(question: str, evidence: list[Evidence], retriever) -> float:
    """How much of the question's meaning the quoted evidence actually covers.

    A plain term-overlap check is far too lenient: "climate change adaptation"
    matches any sentence containing "change", and "ride-hailing companies" matches
    any sentence containing "companies". Weighting each question term by its IDF
    fixes that, because "change" is common and "adaptation" is not.

    Terms the corpus never uses count at full weight and are never covered, so a
    question about cryptocurrency registers as almost entirely unanswered. That is
    the signal a grounded bot needs in order to decline instead of quoting a
    sentence that happens to share one common word.
    """
    terms = query_terms(question)
    if not terms:
        return 1.0

    evidence_terms: set[str] = set()
    for item in evidence:
        evidence_terms.update(tokenize(item.quote))

    total = 0.0
    covered = 0.0
    for term in set(terms):
        weight = retriever.idf(term)
        total += weight
        if term in evidence_terms:
            covered += weight
    if total <= 0:
        return 1.0
    return covered / total


def _out_of_range_year(question: str, retriever) -> int | None:
    """Return a year in the question that no speech covers, if there is one.

    "What did he say about the 2011 election?" is unanswerable for a reason that
    has nothing to do with word overlap: he died in 2015 and this archive stops in
    1995. Detecting the year directly is more reliable than hoping the coverage
    heuristic notices, and it lets the bot say *why* it cannot answer.
    """
    years = sorted(int(doc.date[:4]) for doc in retriever.documents.values())
    if not years:
        return None
    first, last = years[0], years[-1]
    for match in re.finditer(r"\b(1[89]\d{2}|20\d{2})\b", question):
        year = int(match.group(1))
        if year < first or year > last:
            return year
    return None


def build_extractive(question: str, passages: list[Passage], limit: int, retriever=None) -> Answer:
    """Turn retrieved passages into an answer made of Lee Kuan Yew's own sentences.

    A passage is only admitted if one of its sentences actually talks about the
    question. BM25 ranks chunks, and a chunk can score well on a few scattered
    terms while every sentence in it is about something else; quoting that is
    worse than saying nothing.
    """
    query = set(query_terms(question))
    if not query:
        query = set(tokenize(question))

    if retriever is not None:
        missing_year = _out_of_range_year(question, retriever)
        if missing_year is not None:
            years = sorted(int(doc.date[:4]) for doc in retriever.documents.values())
            return Answer(
                question=question,
                answer=(
                    f"The speeches available to me run from {years[0]} to {years[-1]}, "
                    f"so I have nothing on {missing_year}. I will not guess what he would have said."
                ),
                mode="extractive",
                grounded=False,
                confidence=0.0,
                evidence=[],
                note=f"{missing_year} is outside the corpus's range ({years[0]}-{years[-1]}).",
            )

        unseen = _unseen_terms(question, retriever)
        if unseen:
            listed = ", ".join(unseen[:3])
            return Answer(
                question=question,
                answer=(
                    f"The words {listed} do not appear anywhere in the {len(retriever.documents)} "
                    f"transcripts I have, so this is not something Lee Kuan Yew addressed in them. "
                    "I will not guess what he would have said."
                ),
                mode="extractive",
                grounded=False,
                confidence=0.0,
                evidence=[],
                note=f"Outside the corpus vocabulary: {listed}.",
            )

    ranked: list[tuple[float, Passage, str]] = []
    for passage in passages:
        if passage.score < MIN_SCORE:
            continue
        quote, sentence_score = select_quote(passage, query)
        if not quote or sentence_score <= 0:
            continue
        ranked.append((sentence_score, passage, quote))

    # Order by how well the quoted sentences answer, not by the chunk's BM25
    # score, so the lead quote is the most on-point one in the corpus.
    ranked.sort(key=lambda item: (-item[0], -item[1].score, item[1].chunk_id))

    # One quotation per record. Two chunks of the same speech carry the same
    # citation, so showing both looks like a duplicate to a reader even when the
    # sentences differ.
    seen_docs: set[str] = set()
    unique: list[tuple[float, Passage, str]] = []
    for item in ranked:
        if item[1].doc_id in seen_docs:
            continue
        seen_docs.add(item[1].doc_id)
        unique.append(item)
    ranked = unique

    # Keep only evidence that competes with the best passage. Retrieval always
    # returns `limit` chunks, and the tail is usually on the same subject only
    # loosely; listing it invites a reader to read a non-answer as support.
    if ranked:
        floor = ranked[0][0] * EVIDENCE_RELATIVE_FLOOR
        ranked = [item for item in ranked if item[0] >= floor]
    ranked = ranked[:limit]

    evidence = [
        Evidence(
            chunk_id=passage.chunk_id,
            doc_id=passage.doc_id,
            title=passage.title,
            date=passage.date,
            score=round(sentence_score, 4),
            quote=quote,
            citation=Citation(**passage.citation()),
        )
        for sentence_score, passage, quote in ranked
    ]

    if not evidence:
        return Answer(
            question=question,
            answer=_no_answer(question),
            mode="extractive",
            grounded=False,
            confidence=0.0,
            evidence=[],
            note="Retrieval found no passage that addresses this question.",
        )

    if retriever is not None:
        coverage = _weighted_coverage(question, evidence, retriever)
        if coverage < MIN_COVERAGE:
            return Answer(
                question=question,
                answer=_no_answer(question),
                mode="extractive",
                grounded=False,
                confidence=round(coverage, 3),
                evidence=[],
                note=(
                    f"The closest passage covers only {coverage:.0%} of the question's "
                    "distinctive terms, so it is not a real answer."
                ),
            )

    answer = _stitch(evidence)
    return Answer(
        question=question,
        answer=answer,
        mode="extractive",
        grounded=True,
        confidence=_confidence([item[1] for item in ranked], evidence),
        evidence=evidence,
    )


def _stitch(evidence: list[Evidence]) -> str:
    """Lead with the strongest quote, then add a second record only if it says something new.

    Quoting the same point from two different decades is the most convincing
    thing this corpus can do, so a second passage is labelled with its year. It
    must clear two bars: it comes from a different speech, and its meaning is
    not already contained in the first quote. Without the second bar the answer
    repeats itself, because adjacent chunks of one speech overlap by a sentence.
    """
    parts = [_clean_quote(evidence[0].quote)]
    if len(evidence) > 1:
        first, second = evidence[0], evidence[1]
        distinct = _novelty(first.quote, second.quote)
        if second.doc_id != first.doc_id and second.score >= first.score * 0.75 and distinct >= 0.4:
            year = second.date[:4]
            parts.append(f"Speaking in {year}, he put it this way: {_clean_quote(second.quote)}")
    text = " ".join(parts)
    words = text.split()
    if len(words) > MAX_ANSWER_WORDS * 2:
        text = " ".join(words[: MAX_ANSWER_WORDS * 2]) + " ..."
    return text


def _unseen_terms(question: str, retriever) -> list[str]:
    """Question terms that appear nowhere in the corpus.

    This is the most reliable abstention signal the project found, and the eval
    set makes the reason obvious: the answerable questions are composed almost
    entirely of words the speeches use, while every unanswerable one contains at
    least one word that never appears -- cryptocurrency, adaptation, COVID,
    hailing. A word the archive never uses is a topic the archive never discusses.

    Ordinary paraphrase does not trip it, because the corpus is 73k words of
    general English prose and covers the common vocabulary.
    """
    return sorted(term for term in query_terms(question) if retriever.is_unseen(term))


def _novelty(reference: str, candidate: str) -> float:
    """Share of the candidate's content words that the reference does not already have."""
    reference_terms = set(tokenize(reference))
    candidate_terms = set(tokenize(candidate))
    if not candidate_terms:
        return 0.0
    return len(candidate_terms - reference_terms) / len(candidate_terms)


def _clean_quote(quote: str) -> str:
    quote = " ".join(quote.split())
    quote = quote.replace(" - ", "-")
    if quote and quote[0].islower():
        quote = quote[0].upper() + quote[1:]
    return quote


def _no_answer(question: str) -> str:
    """Say so plainly. A grounded bot that guesses is worse than one that declines."""
    return (
        "I could not find this in the speeches available to me, so I will not guess. "
        "The corpus covers 43 transcripts from 1959 to 1995; try naming the policy, "
        "place or decade, or browse the sources directly."
    )
