from __future__ import annotations

from lkyrag.retrieval import Retriever, get_retriever, query_terms, tokenize


def test_corpus_is_loaded():
    retriever = get_retriever()
    assert len(retriever.documents) >= 40
    assert len(retriever.chunk_ids) >= 400


def test_every_chunk_belongs_to_a_known_document():
    retriever = get_retriever()
    for doc_id in retriever.doc_id_of:
        assert doc_id in retriever.documents


def test_query_noise_is_stripped():
    """The speaker's name appears in every chunk, so it must not be a query term."""
    assert "lee" not in query_terms("What did Lee Kuan Yew say about defence?")
    assert "defence" in query_terms("What did Lee Kuan Yew say about defence?")


def test_tokenizer_keeps_years_and_drops_short_tokens():
    tokens = tokenize("The 1965 merger and a b c")
    assert "1965" in tokens
    assert "merger" in tokens
    assert "a" not in tokens


def test_search_returns_relevant_speech():
    retriever = get_retriever()
    hits = retriever.search("role of the press and newspapers", limit=5)
    assert hits
    assert hits[0].doc_id == "lky19880414c"


def test_search_diversifies_across_speeches():
    """One long transcript must not fill every slot."""
    retriever = get_retriever()
    hits = retriever.search("Singapore economy and investment", limit=6)
    per_doc: dict[str, int] = {}
    for hit in hits:
        per_doc[hit.doc_id] = per_doc.get(hit.doc_id, 0) + 1
    assert all(count <= 2 for count in per_doc.values())


def test_empty_query_returns_nothing():
    retriever = get_retriever()
    assert retriever.search("", limit=5) == []


def test_scoring_is_deterministic():
    retriever = get_retriever()
    first = [hit.chunk_id for hit in retriever.search("National Service", limit=5)]
    second = [hit.chunk_id for hit in retriever.search("National Service", limit=5)]
    assert first == second


def test_retriever_handles_empty_corpus():
    retriever = Retriever([], [])
    assert retriever.search("anything", limit=3) == []
