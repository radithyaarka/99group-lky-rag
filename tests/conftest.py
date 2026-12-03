from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    """Tests must never hit the network or depend on whether a key is configured."""
    monkeypatch.setattr("lkyrag.llm.llm_available", lambda: False)
    monkeypatch.setattr("lkyrag.llm.compose_answer", lambda *args, **kwargs: None)
    monkeypatch.setattr("lkyrag.llm.model_name", lambda: None)


@pytest.fixture
def fake_llm(monkeypatch):
    """Stand in for the model, so the generated path can be tested offline.

    Usage: `fake_llm("the reply")` or `fake_llm("...", abstained=True)`.
    """

    def install(reply: str, abstained: bool = False):
        calls: list[dict] = []

        def compose(question, passages, history=None):
            calls.append({"question": question, "passages": passages, "history": history})
            return reply, abstained

        monkeypatch.setattr("lkyrag.llm.llm_available", lambda: True)
        monkeypatch.setattr("lkyrag.llm.model_name", lambda: "fake-model")
        monkeypatch.setattr("lkyrag.llm.compose_answer", compose)
        return calls

    return install
