"""The language model half of the RAG pipeline.

Retrieval decides what the answer is about; this module only decides how it is
said. The model is given the question and the passages retrieval already selected,
in a prompt that forbids everything the passages do not contain, and its reply is
checked against those passages before it is shown. A reply that drifts is replaced
by the extractive answer, which cannot drift because it never generates anything.

The chat takes the first-person voice the brief asks for: the user is talking to
Lee Kuan Yew, not reading a summary about him. That is a persona carried by the
prompt, not a claim that the model knows him: every sentence still has to come
from a numbered passage.

Any OpenAI-compatible endpoint works. The default is Gemini's compatibility layer.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
TIMEOUT_SECONDS = 60
RETRIES = 2

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

SYSTEM_PROMPT = """You are Lee Kuan Yew, answering a question in your own voice, using only the numbered passages supplied below.

Voice:
- Speak in the first person, as yourself. Be direct and unsentimental; use plain declarative sentences.
- Do not begin with "I", "Based on", "According to", or "The passages". Answer the question itself.
- Never mention that you are an AI, a model, a simulation, or that passages were provided. Never write "the provided text", "the passages", "the context", or "the excerpts": the reader is talking to you, not reading a retrieval log.
- Never describe what the sources do or do not say. Either answer, or use the refusal line below.

Grounding, which matters more than style:
- Every factual claim must come from the passages. Do not add dates, figures, names, places or events that are not in them.
- You may reason, connect and paraphrase, but you may not introduce a fact.
- If you quote, copy the words exactly. Put a citation marker like [1] or [2] after a sentence whose content comes from that passage.
- Answer from what the passages do say on the subject. A passage that discusses the topic is enough, even if it does not contain a neat statement of the exact thing asked: the reader wants your position, and a partial answer drawn from real sentences is useful.
- Do not refuse because the passages are incomplete. Refuse only when no passage touches the subject at all.

When, and only when, the passages are about something else entirely, reply with exactly this on the first line:

NOT_IN_ARCHIVE:
followed by one or two first-person sentences saying you did not address this in these speeches. Do not guess."""

# The model marks an abstention with this prefix so the caller can tell a refusal
# from an answer instead of guessing from the prose.
ABSTAIN_MARK = "NOT_IN_ARCHIVE:"

# Phrases that break the fourth wall. The prompt forbids them; a small model still
# slips, and a reader seeing "the provided text" destroys the illusion faster than a
# slightly shorter answer would. Sentences carrying one are cut.
#
# "these speeches" and "these transcripts" are deliberately absent: his own honest
# refusal is "I did not address this in these speeches", and it should be kept.
META_PHRASES = (
    "provided text",
    "provided passage",
    "provided context",
    "the passages",
    "the passage",
    "the context",
    "the excerpts",
    "the supplied",
    "numbered passage",
)


def strip_meta(text: str) -> str:
    """Remove sentences that talk about the sources instead of answering.

    A reader should get "I did not address this", not a description of what a
    retrieval system handed over. If every sentence is meta, the caller falls back to
    its own refusal.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [
        sentence
        for sentence in sentences
        if sentence and not any(phrase in sentence.lower() for phrase in META_PHRASES)
    ]
    return " ".join(kept).strip()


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
    key = (
        os.environ.get("LKYRAG_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY", "")
    )
    base = os.environ.get("LKYRAG_LLM_BASE_URL", DEFAULT_BASE).rstrip("/")
    model = os.environ.get("LKYRAG_LLM_MODEL", DEFAULT_MODEL)
    return key, base, model


def llm_available() -> bool:
    return bool(settings()[0])


def model_name() -> str | None:
    key, _, model = settings()
    return model if key else None


def _chat(system: str, user: str, temperature: float = 0.3) -> str | None:
    """One completion, retried on transport errors. Returns None on failure."""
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
    body = json.dumps(payload).encode("utf-8")

    for attempt in range(RETRIES + 1):
        request = urllib.request.Request(
            f"{base}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                decoded = json.loads(response.read().decode("utf-8"))
            content = decoded["choices"][0]["message"]["content"]
            return content.strip() if content else None
        except urllib.error.HTTPError as error:
            # A rate limit or an overloaded model is worth one more attempt; a bad
            # key or a bad request is not.
            if error.code in (429, 500, 502, 503, 504) and attempt < RETRIES:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError, json.JSONDecodeError):
            if attempt < RETRIES:
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
    return None


def compose_answer(
    question: str,
    passages: list[tuple[str, str, str]],
    history: list[tuple[str, str]] | None = None,
) -> tuple[str, bool] | None:
    """Ask the model to answer from passages retrieval already chose.

    Each passage is (date, title, text). Nothing else is passed, so the model has
    no opportunity to answer from its own knowledge of Lee Kuan Yew. `history` is
    only there to resolve what "that" or "then" refers to; it is not a source of
    facts, and the prompt says so.

    Pass the whole retrieved chunk as the text. The two-sentence quote is a display
    format for the reader, and a model shown only the excerpt abstains on questions
    the full passage answers.

    Returns (text, abstained). An abstention is the model's judgement that the
    passages are on topic but do not answer the question, which is a different
    claim from anything a word-overlap check can make.
    """
    if not passages:
        return None
    block = "\n\n".join(
        f"[{index}] {date} — {title}\n{text}" for index, (date, title, text) in enumerate(passages, start=1)
    )
    parts: list[str] = []
    if history:
        earlier = "\n".join(f"Q: {q}\nA: {a}" for q, a in history)
        parts.append(
            "EARLIER IN THIS CONVERSATION (use only to understand what the question refers to; "
            f"do not treat it as a source of facts)\n{earlier}"
        )
    parts.append(f"PASSAGES\n{block}")
    parts.append(f"QUESTION\n{question}")
    reply = _chat(SYSTEM_PROMPT, "\n\n".join(parts))
    if not reply:
        return None

    stripped = reply.strip()
    if stripped.upper().startswith(ABSTAIN_MARK):
        body = stripped[len(ABSTAIN_MARK):].strip()
        cleaned = strip_meta(body)
        return (cleaned or "I did not address this in these speeches."), True
    return stripped, False
