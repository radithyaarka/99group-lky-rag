"""The RAG arrangement: retrieval decides, the model only phrases, drift is caught."""

from __future__ import annotations

from lkyrag.models import AskRequest, Turn
from lkyrag.service import ChatService

PRESS = "What did he say about the role of the press?"


def _service() -> ChatService:
    return ChatService()


def _faithful_reply(retriever, question: str = PRESS) -> str:
    """A reply built from the quotations actually offered, so it passes the check.

    A stand-in reply written from memory fails for the right reason but tests the
    fallback rather than the happy path, so this reads the evidence first.
    """
    from lkyrag.answer import build_extractive

    passages = retriever.search(question, limit=5)
    answer = build_extractive(question, passages, 5, retriever=retriever)
    first = answer.evidence[0].quote.split()[:25]
    return " ".join(first)


def test_generated_mode_uses_the_model(fake_llm):
    service = _service()
    calls = fake_llm(_faithful_reply(service.retriever))
    answer = service.ask(AskRequest(question=PRESS, mode="generated"))

    assert answer.mode == "generated", answer.note
    assert answer.model == "fake-model"
    assert answer.grounded
    assert calls, "the model should have been called"


def test_model_reads_whole_passages_not_the_short_quotes(fake_llm):
    """A 40-word excerpt is too thin to judge relevance; the model gets the chunk."""
    service = _service()
    calls = fake_llm(_faithful_reply(service.retriever))
    answer = service.ask(AskRequest(question=PRESS, mode="generated"))

    quoted = max(len(item.quote) for item in answer.evidence)
    passed = max(len(body) for _, _, body in calls[0]["passages"])
    assert passed > quoted


def test_model_abstention_is_respected_and_not_measured_for_overlap(fake_llm):
    fake_llm("I did not address this in these speeches.", abstained=True)
    answer = _service().ask(AskRequest(question=PRESS, mode="generated"))

    assert answer.grounded is False
    assert answer.evidence == []
    assert "did not address" in answer.answer
    assert answer.note


def test_an_answer_that_drifts_from_the_passages_is_replaced(fake_llm):
    """Invented facts must not reach the reader even when the prompt failed."""
    fake_llm("I established the Singapore Media Council and appointed an ombudsman to oversee it.")
    answer = _service().ask(AskRequest(question=PRESS, mode="generated"))

    assert answer.mode == "extractive"
    assert "Media Council" not in answer.answer
    assert answer.note and "grounded" in answer.note


def test_citation_markers_are_removed_from_the_prose_and_kept_as_evidence(fake_llm):
    service = _service()
    fake_llm(f"{_faithful_reply(service.retriever)} [1]")
    answer = service.ask(AskRequest(question=PRESS, mode="generated"))

    assert "[1]" not in answer.answer
    assert answer.evidence


def test_a_grouped_citation_is_removed_too(fake_llm):
    """Models write [1, 2] as readily as [1]."""
    service = _service()
    fake_llm(f"{_faithful_reply(service.retriever)} [1, 2]")
    answer = service.ask(AskRequest(question=PRESS, mode="generated"))

    assert "[" not in answer.answer


def test_a_marker_pointing_at_a_missing_passage_is_dropped(fake_llm):
    service = _service()
    fake_llm(f"{_faithful_reply(service.retriever)} [99]")
    answer = service.ask(AskRequest(question=PRESS, mode="generated"))

    assert "[99]" not in answer.answer
    assert answer.evidence


def test_history_reaches_the_model(fake_llm):
    service = _service()
    calls = fake_llm(_faithful_reply(service.retriever))
    history = [Turn(question="What about the press?", answer="A long answer.")]
    service.ask(AskRequest(question=PRESS, mode="generated", history=history))

    assert calls[0]["history"] == [("What about the press?", "A long answer.")]


def test_a_question_the_gates_refuse_never_reaches_the_model(fake_llm):
    """Asking the model about an out-of-scope topic invites an answer from memory."""
    calls = fake_llm("Something invented.")
    answer = _service().ask(AskRequest(question="What did he say about cryptocurrency?", mode="generated"))

    assert not calls, "the model must not be asked about a topic the archive never covers"
    assert answer.grounded is False


def test_without_a_key_the_answer_is_extractive():
    answer = _service().ask(AskRequest(question=PRESS, mode="generated"))

    assert answer.mode == "extractive"
    assert answer.note


def test_a_refusal_does_not_describe_the_retrieval_system(fake_llm):
    """A reader should be told he did not address it, not shown the machinery."""
    from lkyrag.llm import strip_meta

    cleaned = strip_meta(
        "I did not address this in these speeches. The provided text only mentions a mother "
        "in another context."
    )
    assert "did not address" in cleaned
    assert "provided text" not in cleaned


def test_a_bare_follow_up_is_searched_against_the_previous_question():
    """"Give me an example" must mean "of the press", not "of anything"."""
    from lkyrag.service import _is_follow_up, _resolve_follow_up, _subject_terms

    history = [Turn(question="What did you think of the press?", answer="...")]
    assert _is_follow_up("Give me an example of that.")

    resolved = _resolve_follow_up("Give me an example of that.", history)
    assert "press" in resolved

    # The filler stays out of the subject, or the search would match any speech that
    # happens to say "example".
    assert "example" not in _subject_terms("Give me an example of that.")

    # A question with its own subject is left alone.
    assert not _is_follow_up("What did you say about housing?")
    assert _resolve_follow_up("What did you say about housing?", history) == "What did you say about housing?"


def test_a_follow_up_does_not_inherit_the_previous_follow_up_wording():
    """Searching the earlier question whole imported "example" into the next one."""
    from lkyrag.service import _resolve_follow_up

    history = [
        Turn(question="What makes a good leader?", answer="..."),
        Turn(question="Give me an example of that.", answer="..."),
    ]
    resolved = _resolve_follow_up("What did it cost?", history)
    assert "example" not in resolved
    assert "leader" in resolved


def test_extractive_mode_never_calls_the_model(fake_llm):
    calls = fake_llm("unused")
    answer = _service().ask(AskRequest(question=PRESS, mode="extractive"))

    assert not calls
    assert answer.mode == "extractive"
