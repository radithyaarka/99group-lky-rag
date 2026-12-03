from __future__ import annotations

import asyncio

import httpx

from lkyrag.models import Answer, AskRequest
from lkyrag.service import ChatService, grounded_share


def _service() -> ChatService:
    return ChatService()


def _request(method: str, path: str, **kwargs):
    """Call the ASGI app in-process.

    httpx 0.28 dropped the synchronous path through ASGITransport, so each call
    runs its own event loop. This keeps the suite dependency-free instead of
    pulling in pytest-asyncio for eight tests.
    """
    from lkyrag.api import app

    async def run():
        transport = httpx.ASGITransport(app=app, client=("testclient", 123))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(run())


def test_index_renders():
    response = _request("GET", "/")
    assert response.status_code == 200
    assert "Lee Kuan Yew" in response.text


def test_index_is_a_chat_interface_not_a_document():
    """The page must open ready to type, with no scrolling needed to find the box."""
    html = _request("GET", "/").text
    assert 'id="composer"' in html
    assert 'id="chat"' in html
    assert "Ask Lee Kuan Yew a question" in html


def test_index_reports_whether_a_model_is_configured():
    html = _request("GET", "/").text
    assert 'class="pill' in html
    assert "his voice" in html or "his own words" in html


def test_health_reports_corpus_size():
    payload = _request("GET", "/api/health").json()
    assert payload["status"] == "ok"
    assert payload["documents"] >= 40
    assert payload["last_year"] >= 1990


def test_stats_endpoint():
    payload = _request("GET", "/api/stats").json()
    assert payload["first_year"] <= 1959
    assert sum(payload["kinds"].values()) == payload["documents"]


def test_documents_endpoint_lists_sources():
    payload = _request("GET", "/api/documents").json()
    assert len(payload["documents"]) >= 40
    assert all(doc["source_url"].startswith("http") for doc in payload["documents"])


def test_ask_endpoint_returns_grounded_answer():
    response = _request("POST", "/api/ask", json={"question": "What did he say about the press?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["grounded"] is True
    assert payload["evidence"]


def test_ask_rejects_a_too_short_question():
    response = _request("POST", "/api/ask", json={"question": "ab"})
    assert response.status_code == 422


def test_passages_endpoint_exposes_raw_retrieval():
    payload = _request("GET", "/api/passages", params={"q": "meritocracy"}).json()
    assert payload["query"] == "meritocracy"
    assert isinstance(payload["passages"], list)


def test_unknown_speech_returns_404():
    response = _request("GET", "/api/speech/nope")
    assert response.status_code == 404


def test_generated_mode_without_a_key_falls_back():
    """With no key the service must answer extractively rather than fail."""
    answer = _service().ask(AskRequest(question="What did he say about the press?", mode="generated"))
    assert isinstance(answer, Answer)
    assert answer.grounded
    assert answer.mode == "extractive"
    assert answer.note


def test_grounded_share_detects_invented_content():
    """An invented institution must score lower than a faithful paraphrase."""
    service = _service()
    answer = service.ask(AskRequest(question="What did he say about the press?"))
    retriever = service.retriever

    paraphrase = grounded_share(
        "He argued the press had a role that differed by country.", answer.evidence, retriever
    )
    invented = grounded_share(
        "He announced the Singapore Media Council Act and appointed a press ombudsman.",
        answer.evidence,
        retriever,
    )
    assert invented < paraphrase
