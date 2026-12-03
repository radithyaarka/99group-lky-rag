"""Optional LLM paraphrasing of retrieved evidence.

The model never answers from its own knowledge. It receives the question and the
passages retrieval already selected, and is asked to write a short answer using
only those passages. If no key is configured, or the call fails, the caller
falls back to the extractive answer rather than surfacing an error.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
TIMEOUT_SECONDS = 60

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

SYSTEM_PROMPT = """You answer questions about Lee Kuan Yew's views using ONLY the numbered passages supplied.

Rules:
- Every factual claim must come from a passage. Do not add dates, numbers, names, or events that are not in them.
- Write 2 to 4 sentences in the third person ("Lee Kuan Yew argued..."). Do not impersonate him.
- Do not invent quotations. If you quote, copy the words exactly as they appear.
- If the passages do not answer the question, say so in one sentence instead of guessing.
- Do not mention "the passages" or "the context"; the interface shows the citations separately.

Reply with plain prose only. No headings, no bullet points, no source list."""


def _load_env_file() -> None:
    """Populate os.environ from .env without overriding real environment variables."""
    if not ENV_FILE.is_file():
        return
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and not os.environ.get(name):
            os.environ[name] = value


_load_env_file()


def settings() -> tuple[str, str, str]:
    key = os.environ.get("LKYRAG_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    base = os.environ.get("LKYRAG_LLM_BASE_URL", DEFAULT_BASE).rstrip("/")
    model = os.environ.get("LKYRAG_LLM_MODEL", DEFAULT_MODEL)
    return key, base, model


def llm_available() -> bool:
    return bool(settings()[0])


def model_name() -> str | None:
    key, _, model = settings()
    return model if key else None


def _chat(system: str, user: str, temperature: float = 0.2) -> str | None:
    key, base, model = settings()
    if not key:
        return None

    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, ValueError, TimeoutError, json.JSONDecodeError):
        return None


def compose_answer(question: str, passages: list[tuple[str, str, str]]) -> str | None:
    """Ask the model to phrase an answer from passages already chosen by retrieval.

    `passages` is a list of (date, title, text). Nothing else is passed, so the
    model has no opportunity to answer from memory.
    """
    if not passages:
        return None
    block = "\n\n".join(
        f"[{index}] {date} — {title}\n{text}" for index, (date, title, text) in enumerate(passages, start=1)
    )
    user = f"PASSAGES\n{block}\n\nQUESTION\n{question}"
    return _chat(SYSTEM_PROMPT, user)
