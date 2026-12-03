"""Score the generated (RAG) path against the same labelled set.

`run_eval.py` is retrieval-only and offline. This script scores what a reader
actually sees when a key is configured: whether the model answered, whether it
declined when it should have, and whether it broke character.

It costs one model call per question, so it is not part of the test suite. Run it
before claiming a number in the README.

Two failure modes are counted separately because they are not equally bad:
  * a false answer -- the bot asserted something the archive does not support;
  * a false decline -- the bot refused a question the archive answers.
For an archive, the first is worse, and the abstention prompt is written accordingly.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lkyrag import llm  # noqa: E402
from lkyrag.models import AskRequest  # noqa: E402
from lkyrag.service import ChatService  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.jsonl"
REPORT = ROOT / "eval" / "results-generated.md"

# Phrases that mean the model stepped out of character. Checked, not assumed.
META = (
    "the passage",
    "the provided",
    "as an ai",
    "language model",
    "i cannot browse",
    "based on the context",
)
# A refusal phrased in the third person about him ("Lee Kuan Yew did not...") is
# still an answer in this product; only first-person refusals are expected, but
# either is acceptable, so nothing is scored on it.
THIRD_PERSON = re.compile(r"\b(Lee Kuan Yew|he|his)\b")


def main() -> int:
    service = ChatService()
    if not service.stats().llm_available:
        print("no API key configured: %s cannot measure the generated path" % REPORT.name)
        return 1

    rows = [
        json.loads(line)
        for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    result: dict[str, list[dict]] = {}
    for row in rows:
        kind = row.get("kind") or ("answerable" if row["answerable"] else "unanswerable")
        answer = service.ask(AskRequest(question=row["question"], limit=5, mode="generated"))
        leaked = [phrase for phrase in META if phrase in answer.answer.lower()]
        result.setdefault(kind, []).append(
            {
                "id": row["id"],
                "question": row["question"],
                "grounded": answer.grounded,
                "mode": answer.mode,
                "answer": answer.answer,
                "leaked_meta": leaked,
            }
        )
        mark = "ok  " if answer.mode == "generated" else "fall"
        print(f"  {mark} {row['id']} grounded={answer.grounded} {row['question'][:56]}")

    def tally(kind: str) -> tuple[int, int]:
        group = result.get(kind, [])
        return sum(1 for r in group if r["grounded"]), len(group)

    answered, total_answerable = tally("answerable")
    paraphrase_ok, paraphrase_total = tally("paraphrase")
    personal_answered, personal_total = tally("personal")
    unanswerable_group = result.get("unanswerable", [])
    declined = sum(1 for r in unanswerable_group if not r["grounded"])
    leaked = sum(1 for group in result.values() for r in group if r["leaked_meta"])
    generated = sum(1 for group in result.values() for r in group if r["mode"] == "generated")

    lines = [
        "# Generated-mode results",
        "",
        f"`{pathlib.Path(__file__).name}` with model `{service.stats().model}`.",
        f"{generated} of {len(rows)} answers came from the model; the rest fell back to his",
        "own words because a gate refused the question or the reply was not grounded.",
        "",
        "## Scores",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Answerable answered | {answered}/{total_answerable} |",
        f"| Paraphrase answered | {paraphrase_ok}/{paraphrase_total} |",
        f"| Unanswerable declined | {declined}/{len(unanswerable_group)} |",
        f"| Personal questions answered (should be 0) | {personal_answered}/{personal_total} |",
        f"| Answers that broke character | {leaked} |",
        "",
        "`Personal questions answered` counts answers to questions about the man himself.",
        "The corpus is speeches, so a non-zero here is a confident wrong answer rather",
        "than a score to raise.",
        "",
        "## Every question",
        "",
        "| id | kind | grounded | answer |",
        "| --- | --- | --- | --- |",
    ]
    for kind, group in result.items():
        for row in group:
            text = " ".join(row["answer"].split()).replace("|", "/")[:200]
            lines.append(f"| {row['id']} | {kind} | {'yes' if row['grounded'] else 'no'} | {text} |")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    print(f"answerable {answered}/{total_answerable}")
    print(f"paraphrase {paraphrase_ok}/{paraphrase_total}")
    print(f"unanswerable declined {declined}/{len(unanswerable_group)}")
    print(f"personal (should be 0) {personal_answered}/{personal_total}")
    print(f"broke character {leaked}")
    print(f"-> {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
