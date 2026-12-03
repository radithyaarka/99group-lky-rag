"""Score retrieval and abstention against the labelled eval set.

Metrics, chosen because each one maps to a failure a reader would notice:

  * recall@k    -- did the right speech appear in the top k passages? This is the
                   ceiling on everything downstream: an answer cannot be grounded
                   in a record retrieval never returned.
  * MRR         -- how high the right record ranked, so a system that buries the
                   answer at position 5 is not treated as equal to one that puts
                   it first.
  * abstention  -- for questions the corpus cannot answer, the share where the bot
                   declined. A grounded bot that guesses is the worst outcome for
                   an archive.
  * paraphrase  -- the same corpus asked in a reader's words. Scored separately from
                   the answerable set, because a retriever that only matches his own
                   vocabulary passes the first group and fails this one.

The threshold sweep exists because MIN_COVERAGE in answer.py is a constant; this
reports what it costs before it is fixed rather than after.

The run is retrieval-only and therefore offline. The generated mode is not scored
here: it needs an API key, it is non-deterministic, and what it adds is phrasing
rather than retrieval, so the numbers below are the floor rather than the whole
system. `tests/test_rag.py` covers the model path with a stand-in.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lkyrag.answer import build_extractive  # noqa: E402
from lkyrag.retrieval import get_retriever  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results.json"
REPORT = ROOT / "eval" / "results.md"

DEPTHS = (1, 3, 5)


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(depth: int, limit: int = 8) -> dict:
    retriever = get_retriever()
    rows = load_questions()

    recall = {k: 0 for k in DEPTHS}
    reciprocal_ranks: list[float] = []
    declined_correctly = 0
    answered_when_should_not = 0
    declined_when_should_answer = 0
    details: list[dict] = []

    def kind_of(row: dict) -> str:
        return row.get("kind") or ("answerable" if row["answerable"] else "unanswerable")

    # Retrieval recall only makes sense where one record is the right one.
    judged = [row for row in rows if row["expected_doc_ids"]]
    unanswerable = [row for row in rows if kind_of(row) == "unanswerable"]

    for row in judged:
        hits = retriever.search(row["question"], limit=limit)
        doc_ids = [hit.doc_id for hit in hits]
        rank = next((i for i, doc in enumerate(doc_ids) if doc in row["expected_doc_ids"]), None)
        for k in DEPTHS:
            if rank is not None and rank < k:
                recall[k] += 1
        if rank is not None:
            reciprocal_ranks.append(1.0 / (rank + 1))

        answer = build_extractive(row["question"], hits, limit=5, retriever=retriever)
        if not answer.grounded:
            declined_when_should_answer += 1

        details.append(
            {
                "id": row["id"],
                "kind": kind_of(row),
                "question": row["question"],
                "expected": row["expected_doc_ids"],
                "rank": None if rank is None else rank + 1,
                "top": doc_ids[:3],
                "grounded": answer.grounded,
                "confidence": answer.confidence,
            }
        )

    # Paraphrase questions have no single right record; only grounding is scored.
    by_kind: dict[str, list[dict]] = {}
    for row in rows:
        if row in judged:
            continue
        hits = retriever.search(row["question"], limit=limit)
        answer = build_extractive(row["question"], hits, limit=5, retriever=retriever)
        kind = kind_of(row)
        by_kind.setdefault(kind, []).append(
            {
                "id": row["id"],
                "kind": kind,
                "question": row["question"],
                "grounded": answer.grounded,
                "confidence": answer.confidence,
                "answer": answer.answer[:220],
            }
        )
        if row["answerable"] and not answer.grounded:
            declined_when_should_answer += 1

    for row in unanswerable:
        hits = retriever.search(row["question"], limit=limit)
        answer = build_extractive(row["question"], hits, limit=5, retriever=retriever)
        if not answer.grounded:
            declined_correctly += 1
        else:
            answered_when_should_not += 1

    n_judged = len(judged) or 1
    n_unanswerable = len(unanswerable) or 1
    paraphrase = by_kind.get("paraphrase", [])
    personal = by_kind.get("personal", [])

    return {
        "depth": depth,
        "questions": len(rows),
        "counts": {
            "answerable": len([r for r in rows if kind_of(r) == "answerable"]),
            "paraphrase": len(paraphrase),
            "unanswerable": len([r for r in rows if kind_of(r) == "unanswerable"]),
            "personal": len(personal),
        },
        "recall": {f"recall@{k}": round(recall[k] / n_judged, 3) for k in DEPTHS},
        "mrr": round(sum(reciprocal_ranks) / n_judged, 3),
        "abstention_accuracy": round(declined_correctly / n_unanswerable, 3),
        "false_answers": answered_when_should_not,
        "false_declines": declined_when_should_answer,
        "paraphrase_grounded": sum(1 for r in paraphrase if r["grounded"]),
        "paraphrase_total": len(paraphrase),
        "personal_grounded": sum(1 for r in personal if r["grounded"]),
        "personal_total": len(personal),
        "details": details,
        "by_kind": by_kind,
    }


def threshold_sweep() -> list[dict]:
    """Report abstention and coverage across the coverage threshold.

    Coverage is the safety net, not the main gate: the unseen-term check does
    most of the abstention work. This sweep documents what the net costs, so the
    constant in answer.py is a measured choice rather than a guess.
    """
    import lkyrag.answer as answer_module

    retriever = get_retriever()
    rows = load_questions()
    original = answer_module.MIN_COVERAGE
    sweep: list[dict] = []
    try:
        for threshold in (0.20, 0.30, 0.35, 0.40, 0.50, 0.60):
            answer_module.MIN_COVERAGE = threshold
            kept = 0
            declined = 0
            # Only the two groups the threshold is supposed to trade between. Personal
            # questions are excluded: the extractive layer cannot tell them from a
            # policy question, so folding them in would make the net look better than
            # it is by counting a failure as a successful decline.
            judged = [row for row in rows if (row.get("kind") or "") in ("answerable", "unanswerable")]
            for row in judged:
                hits = retriever.search(row["question"], limit=8)
                result = build_extractive(row["question"], hits, limit=5, retriever=retriever)
                if row["answerable"]:
                    kept += 1 if result.grounded else 0
                else:
                    declined += 1 if not result.grounded else 0
            sweep.append(
                {
                    "min_coverage": threshold,
                    "answerable_answered": kept,
                    "answerable_total": sum(1 for row in judged if row["answerable"]),
                    "unanswerable_declined": declined,
                    "unanswerable_total": sum(1 for row in judged if not row["answerable"]),
                }
            )
    finally:
        answer_module.MIN_COVERAGE = original
    return sweep


def unseen_term_report() -> list[dict]:
    """Which questions the vocabulary gate catches, and on which word.

    This is the mechanism that actually produces abstention, so it gets its own
    table in the report rather than being buried in one accuracy number.
    """
    from lkyrag.answer import _unseen_terms

    retriever = get_retriever()
    rows: list[dict] = []
    for row in load_questions():
        unseen = _unseen_terms(row["question"], retriever)
        rows.append(
            {
                "id": row["id"],
                "answerable": row["answerable"],
                "unseen": unseen,
                "question": row["question"],
            }
        )
    return rows


def write_report(payload: dict, sweep: list[dict], unseen: list[dict]) -> None:
    counts = payload["counts"]
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python scripts/run_eval.py` and retrieval-only, so it runs without a key.",
        "",
        f"The set is {counts['answerable']} answerable questions (each written against one specific",
        f"transcript), {counts['paraphrase']} asked in a reader's words rather than his,",
        f"{counts['unanswerable']} the corpus genuinely cannot answer, and {counts['personal']} about",
        "the man rather than his policies.",
        "",
        "## Retrieval (answerable set only)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for key, value in payload["recall"].items():
        lines.append(f"| {key} | {value:.3f} |")
    lines.append(f"| MRR | {payload['mrr']:.3f} |")

    lines += [
        "",
        "## Grounding",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Abstention accuracy (unanswerable declined) | {payload['abstention_accuracy']:.3f} |",
        f"| False answers (should have declined) | {payload['false_answers']} |",
        f"| False declines (should have answered) | {payload['false_declines']} |",
        f"| Paraphrase answered | {payload['paraphrase_grounded']}/{payload['paraphrase_total']} |",
        f"| Personal questions wrongly answered | {payload['personal_grounded']}/{payload['personal_total']} |",
        "",
        "The paraphrase row is the honest measure of the retriever: the answerable set is",
        "phrased with his own vocabulary, and a lexical index is expected to do well there.",
        "",
        "The personal row is a failure count, not a score. These questions are about the man,",
        "and the corpus is speeches, so it records what he argued in public rather than what he",
        "felt. Every one that the *extractive* mode answers is a confident wrong answer:",
        '"What did your mother mean to you?" is answered with "I do not mean extra benefits or',
        'wages", because the words overlap and the meaning does not. The generated mode declines',
        "these, which is the clearest thing the model adds to this pipeline: judging whether",
        "evidence answers the question is not a lexical operation.",
        "",
        "## Paraphrase questions",
        "",
        "| id | grounded | question |",
        "| --- | --- | --- |",
    ]
    for row in payload["by_kind"].get("paraphrase", []):
        lines.append(f"| {row['id']} | {'yes' if row['grounded'] else 'no'} | {row['question']} |")

    if payload["by_kind"].get("personal"):
        lines += [
            "",
            "## Personal questions",
            "",
            "| id | grounded | question |",
            "| --- | --- | --- |",
        ]
        for row in payload["by_kind"]["personal"]:
            lines.append(f"| {row['id']} | {'yes' if row['grounded'] else 'no'} | {row['question']} |")

    lines += [
        "",
        "## Threshold sweep",
        "",
        "`MIN_COVERAGE` is the share of a question's IDF-weighted terms the quoted",
        "evidence must cover before the answer counts as grounded. It is the knob",
        "that trades false answers against false declines:",
        "",
        "| MIN_COVERAGE | Answerable answered | Unanswerable declined |",
        "| --- | --- | --- |",
    ]
    for row in sweep:
        lines.append(
            f"| {row['min_coverage']:.2f} | {row['answerable_answered']}/{row['answerable_total']} "
            f"| {row['unanswerable_declined']}/{row['unanswerable_total']} |"
        )

    misses = [d for d in payload["details"] if d["expected"] and (d["rank"] is None or d["rank"] > 3)]
    if misses:
        lines += ["", "## Retrieval misses (rank > 3 or absent)", ""]
        for item in misses:
            lines.append(f"- **{item['id']}** {item['question']}")
            lines.append(f"  - expected `{', '.join(item['expected'])}`, got `{', '.join(item['top'])}`")

    if unseen:
        lines += [
            "",
            "## Vocabulary gate",
            "",
            "A question is declined when it contains a word no transcript uses. This is the",
            "mechanism that produces most of the abstention, so it is listed per question.",
            "",
            "| id | unseen terms | answerable | question |",
            "| --- | --- | --- | --- |",
        ]
        for row in unseen:
            terms = ", ".join(row["unseen"]) or "—"
            lines.append(
                f"| {row['id']} | {terms} | {'yes' if row['answerable'] else 'no'} | {row['question']} |"
            )

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    payload = evaluate(depth=5)
    sweep = threshold_sweep()
    unseen = unseen_term_report()
    payload["threshold_sweep"] = sweep
    payload["unseen_terms"] = unseen

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, sweep, unseen)

    print(f"recall@1 {payload['recall']['recall@1']:.3f}   "
          f"recall@3 {payload['recall']['recall@3']:.3f}   "
          f"recall@5 {payload['recall']['recall@5']:.3f}   MRR {payload['mrr']:.3f}")
    print(f"abstention accuracy {payload['abstention_accuracy']:.3f}   "
          f"false answers {payload['false_answers']}   false declines {payload['false_declines']}")
    print("threshold sweep:", [
        (r["min_coverage"], r["answerable_answered"], r["unanswerable_declined"]) for r in sweep
    ])
    print(f"paraphrase grounded {payload['paraphrase_grounded']}/{payload['paraphrase_total']}   "
          f"personal grounded {payload['personal_grounded']}/{payload['personal_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
