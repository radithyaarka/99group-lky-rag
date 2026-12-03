from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    """Tests must never hit the network or depend on whether a key is configured."""
    monkeypatch.setattr("lkyrag.llm.llm_available", lambda: False)
    monkeypatch.setattr("lkyrag.llm.compose_answer", lambda question, passages: None)
