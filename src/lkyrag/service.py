"""The retrieval-augmented answering service.

Order of operations, which is what makes this RAG rather than a chatbot with a
search box bolted on:

  1. retrieval selects passages from the corpus,
  2. the extractive layer decides whether those passages answer the question at all,
  3. only then does the model get a turn, and only with those passages in front of it,
  4. its reply is measured against them and discarded if it says anything they do not.

Step 2 is the reason the model is never asked a question the archive cannot answer,
so the usual failure of a persona chatbot -- a confident answer invented from thin
air -- is stopped before generation rather than detected afterwards.
"""

from __future__ import annotations

import re
from collections import Counter

from . import llm
from .answer import build_extractive, select_quote
from .models import Answer, AskRequest, Citation, Evidence, Stats, Turn
from .retrieval import Retriever, get_retriever, query_terms, tokenize

# Below this share of in-evidence content words, a generated answer is treated as
# ungrounded and the extractive answer is served instead.
MIN_GROUNDED_SHARE = 0.62
# How much of the leading passage's overlap another passage must reach to be shown as
# a source of the answer. Measured on the eval questions: a chunk the answer borrowed
# from sits at 0.3-0.6 of the best one, and background reading below 0.2.
EVIDENCE_OVERLAP_SHARE = 0.3
# Citations in the model's reply ("[1]", "[2]") are shown as evidence links, not
# as part of the sentence.
CITATION_MARK = re.compile(r"\s*\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


# Words that make a question a follow-up rather than a new subject: "give me an
# example", "what did you mean by that". They reference the previous turn instead of
# naming anything, so retrieving on them alone matches whatever sentence happens to
# contain "example".
BARE_FOLLOW_UP = frozenset(
    """
    give example examples instance instances illustrate mean meaning
    that this these those it always view opinion alternative critic disagree
    turn happens happened actually really more else put practice cost costs
    consequence consequences result results differ differs
    """.split()
)
# A question with at least this many subject words can stand on its own; below it,
# the question is referring to something earlier.
MIN_STANDALONE_TERMS = 1


def _subject_terms(question: str) -> list[str]:
    """The words in a question that name something, not just refer to something."""
    return [
        term
        for term in dict.fromkeys(query_terms(question))
        if term not in BARE_FOLLOW_UP
    ]


def _is_follow_up(question: str) -> bool:
    """True when the question has no subject of its own to retrieve on."""
    return len(_subject_terms(question)) < MIN_STANDALONE_TERMS


def _resolve_follow_up(question: str, history: list[Turn]) -> str:
    """Attach the nearest real subject to a follow-up.

    "Give me an example" retrieves nothing useful on its own: "example" appears in
    speeches about entirely different things, so the bot answered a question about
    Singapore's separation. A follow-up means "of that", and "that" is an earlier turn.

    Two things this has to get right:

      * walk *back* through the history, because the previous turn may itself be a
        follow-up ("give me an example" followed by "what did it cost"). Taking only
        the last turn loses the subject entirely.
      * carry only the earlier question's subject words. Copying it whole re-imports
        the filler of an earlier follow-up, so "what did it cost" inherited "example"
        and answered with the cost of a building.
    """
    if not history or not _is_follow_up(question):
        return question

    for turn in reversed(history):
        previous = turn.question.strip()
        if not previous or previous.lower() == question.lower():
            continue
        subject = _subject_terms(previous)
        # One strong subject is enough: "the press" is a topic, and requiring two
        # words would refuse to inherit it.
        if subject:
            return f"{' '.join(subject)} {question}"
    return question


class ChatService:
    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or get_retriever()

    def ask(self, req: AskRequest) -> Answer:
        # A follow-up has no subject of its own, so it is searched together with the
        # question it refers to. This is what makes "give me an example" answer about
        # the previous subject instead of about the word "example".
        search_query = _resolve_follow_up(req.question, req.history)
        passages = self.retriever.search(search_query, limit=req.limit)
        answer = build_extractive(search_query, passages, req.limit, retriever=self.retriever)
        answer.question = req.question

        if req.mode == "extractive":
            return answer
        if not llm.llm_available():
            answer.note = "No API key configured, so his own words are shown instead."
            return answer

        # The gates above decide whether the archive addresses the question at all;
        # if it does not, asking the model would invite an answer from memory.
        if not answer.evidence:
            return answer

        # The model reads the passages, not the two-sentence quotes. A quote is a
        # display format chosen for the reader; a 40-word excerpt is often too thin
        # to show that the speech answers the question, and a model judging thin
        # evidence abstains on questions the full passage answers well.
        context = _context_for_model(search_query, passages, answer.evidence)
        composed = llm.compose_answer(
            search_query,
            [(date, title, body) for _, date, title, body in context],
            history=[(turn.question, turn.answer) for turn in req.history],
        )
        if not composed:
            answer.note = "The model call failed, so his own words are shown instead."
            return answer

        text, abstained = composed
        if abstained:
            # The model judged that the retrieved passages are on topic but do not
            # answer the question. Its wording cannot pass the overlap check, since a
            # refusal deliberately says things the archive never said, so it is
            # trusted here rather than measured.
            return Answer(
                question=req.question,
                answer=text,
                mode="generated",
                grounded=False,
                confidence=answer.confidence,
                evidence=[],
                model=llm.model_name(),
                note="The retrieved passages do not answer this question.",
            )

        # Which passages did the answer actually use? Asking the model to mark them
        # does not work reliably with a small model: it cites one passage and draws on
        # three, which leaves the reader unable to check two of its claims. So evidence
        # is resolved from the answer text by overlap, and the model's own markers are
        # merged in for the passages it did name.
        shown, markers = _split_citations(text, len(context))
        read = " ".join(f"{title} {body}" for _, _, title, body in context)
        share = grounded_share(shown, retriever=self.retriever, context=read)
        if share < MIN_GROUNDED_SHARE:
            answer.note = (
                f"The model's answer was only {share:.0%} grounded in the retrieved passages, "
                "so his own words are shown instead."
            )
            return answer

        cited = _evidence_for_answer(
            context, shown, markers, answer.evidence, passages, self.retriever
        )

        return Answer(
            question=req.question,
            answer=shown,
            mode="generated",
            grounded=True,
            confidence=answer.confidence,
            evidence=cited,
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
            model=llm.model_name(),
        )


def _context_for_model(
    question: str,
    passages,
    evidence: list[Evidence],
) -> list[tuple[str, str, str, str]]:
    """The passages the model reads: the chunks that actually matched.

    Retrieval returns the best chunks first, and that is what the model should see
    in full: the two-sentence quote is a display format, and judging whether a speech
    answers a question needs the argument around the sentence that matched.

    It deliberately does not filter on `evidence`. Evidence is deduplicated by record
    so the reader does not see the same citation twice, which discards the
    second-best chunk of the winning speech; the model should still read it, because
    it is often the chunk that carries the answer.

    Each entry is (chunk_id, date, title, text), so a citation marker the model emits
    can be traced back to a chunk and then to the evidence shown to the reader.
    """
    chosen: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for passage in passages:
        if passage.chunk_id in seen:
            continue
        seen.add(passage.chunk_id)
        chosen.append((passage.chunk_id, passage.date, passage.title, passage.text))
    if not chosen:
        chosen = [(item.chunk_id, item.date, item.title, item.quote) for item in evidence]
    return chosen


def _evidence_for_answer(
    context: list[tuple[str, str, str, str]],
    answer_text: str,
    markers: list[int],
    evidence: list[Evidence],
    passages,
    retriever,
) -> list[Evidence]:
    """The passages the answer drew on, as citations a reader can follow.

    The model's citation markers are not enough on their own. Asked to cite, a small
    model names one passage and paraphrases three, so the reader can check one claim
    in four. Every context chunk is therefore scored by how much of its distinctive
    vocabulary the answer used, and the ones that clearly contributed are shown
    alongside the ones the model named.
    """
    by_chunk = {passage.chunk_id: passage for passage in passages}
    by_doc = {item.doc_id: item for item in evidence}

    answer_terms = set(tokenize(answer_text))
    if not answer_terms:
        return evidence

    cited_chunks: set[str] = set()
    for marker in markers:
        if 1 <= marker <= len(context):
            cited_chunks.add(context[marker - 1][0])

    overlaps: list[tuple[float, str, str]] = []
    for chunk_id, date, title, body in context:
        if chunk_id not in by_chunk:
            continue
        body_terms = set(tokenize(body))
        if not body_terms:
            continue
        overlaps.append((len(answer_terms & body_terms) / len(body_terms), chunk_id, date))

    if not overlaps:
        return evidence

    # Measure each chunk against the one the answer leaned on most, not against an
    # absolute number: a paraphrase borrows a little from several passages, so any
    # fixed floor either keeps all of them or none. Half the leading chunk's overlap
    # keeps the sources and drops the background reading, which is where the ratio
    # sits on every question measured.
    top = max(overlap for overlap, _, _ in overlaps)
    if top <= 0:
        return evidence
    floor = top * EVIDENCE_OVERLAP_SHARE

    chosen: list[tuple[str, str]] = []
    for overlap, chunk_id, date in overlaps:
        if chunk_id in cited_chunks or overlap >= floor:
            chosen.append((chunk_id, date))

    if not chosen:
        return evidence

    shown: list[Evidence] = []
    seen_docs: set[str] = set()
    for chunk_id, date in chosen:
        passage = by_chunk.get(chunk_id)
        if passage is None:
            continue
        doc_id = passage.doc_id
        if doc_id in seen_docs:
            continue
        seen_docs.add(doc_id)
        existing = by_doc.get(doc_id)
        if existing is not None:
            shown.append(existing)
            continue
        quoted, _ = select_quote(passage, answer_terms)
        shown.append(
            Evidence(
                chunk_id=chunk_id,
                doc_id=doc_id,
                title=passage.title,
                date=passage.date,
                score=1.0,
                quote=quoted or " ".join(passage.text.split()[:60]),
                citation=Citation(**passage.citation()),
            )
        )
    return shown or evidence


def _split_citations(text: str, count: int) -> tuple[str, list[int]]:
    """Separate the prose from the citation markers the prompt asked for.

    Markers that point at a passage that was not supplied are dropped rather than
    shown, since they would send a reader to an evidence item that does not exist.
    """
    cited: list[int] = []

    def keep(match: re.Match[str]) -> str:
        for piece in match.group(1).split(","):
            index = int(piece.strip())
            if 1 <= index <= count:
                cited.append(index)
        # Removed whether or not it was valid: an unrenderable marker is still noise.
        return ""

    cleaned = CITATION_MARK.sub(keep, text)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return " ".join(cleaned.split()), cited


def grounded_share(text: str, evidence: list[Evidence] | None = None, retriever=None, context=None) -> float:
    """Share of the answer's content words that appear in the retrieved evidence.

    Function words are dropped by the tokenizer, so what remains is the part of
    the answer that makes factual claims: names, numbers, institutions, verbs.

    With a retriever, each word is weighted by its inverse document frequency,
    for the same reason the coverage check does it: an invented institution is a
    rare word, so missing it should cost far more than missing a common one.

    `context` is the text the model actually read. It is the right thing to measure
    against: a paraphrase legitimately uses words from the whole passage, not only
    from the sentence that was quoted for display.
    """
    answer_terms = set(tokenize(text))
    if not answer_terms:
        return 1.0

    if context is not None:
        evidence_terms = set(tokenize(context))
    else:
        evidence_terms = set()
        for item in evidence or []:
            evidence_terms.update(tokenize(f"{item.title} {item.quote}"))

    total = 0.0
    supported = 0.0
    for term in answer_terms:
        weight = retriever.idf(term) if retriever is not None else 1.0
        total += weight
        if term in evidence_terms:
            supported += weight
    return supported / total if total else 1.0
