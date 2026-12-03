from __future__ import annotations

from lkyrag.answer import build_extractive, select_quote, split_sentences
from lkyrag.retrieval import get_retriever


def _ask(question: str, limit: int = 5):
    retriever = get_retriever()
    return build_extractive(question, retriever.search(question, limit=8), limit, retriever=retriever)


def test_answer_is_grounded_for_an_answerable_question():
    answer = _ask("What did he say about the role of the press?")
    assert answer.grounded
    assert answer.evidence
    assert answer.confidence > 0.5


def test_answer_quotes_the_corpus_verbatim():
    """Every quoted sentence must exist in the chunk it cites."""
    retriever = get_retriever()
    chunk_text = {
        chunk_id: text for chunk_id, text in zip(retriever.chunk_ids, retriever.texts)
    }
    answer = _ask("What did he say about the role of the press?")
    for item in answer.evidence:
        quote = item.quote.replace(" ...", "")
        body = chunk_text[item.chunk_id]
        for sentence in split_sentences(quote):
            assert sentence.strip() in body


def test_citation_carries_the_source_url():
    answer = _ask("What did he say about National Service?")
    for item in answer.evidence:
        assert item.citation.source_url.startswith("https://www.nas.gov.sg/")


def test_unanswerable_topic_is_declined():
    answer = _ask("What did he say about cryptocurrency regulation?")
    assert not answer.grounded
    assert answer.evidence == []
    assert answer.confidence == 0.0


def test_out_of_range_year_is_declined_with_a_reason():
    answer = _ask("What was his opinion on the 2011 general election result?")
    assert not answer.grounded
    assert "2011" in answer.answer
    assert "1995" in answer.answer or "1959" in answer.answer


def test_year_inside_the_corpus_is_not_blocked():
    answer = _ask("What did he say about the Speak Mandarin Campaign in 1989?")
    assert answer.grounded


def test_select_quote_rejects_an_off_topic_passage():
    """A chunk with no sentence overlapping the question must not be quoted."""
    retriever = get_retriever()
    passage = retriever.search("cryptocurrency", limit=1)
    if passage:
        quote, score = select_quote(passage[0], {"cryptocurrency"})
        assert quote == "" or score == 0.0


def test_declining_answer_explains_the_corpus_range():
    answer = _ask("What did he say about the internet?")
    if not answer.grounded:
        assert "1959" in answer.answer and "1995" in answer.answer


def test_split_sentences_protects_abbreviations():
    sentences = split_sentences("Mr. Lee met Dr. Goh. They spoke about housing.")
    assert len(sentences) == 2
