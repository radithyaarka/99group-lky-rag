"""Ask the archive a question from the terminal."""

from __future__ import annotations

import argparse
import sys

from .models import AskRequest
from .service import ChatService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lkyrag",
        description="Ask a policy question of Lee Kuan Yew's speeches, 1959-1995.",
    )
    parser.add_argument("question", nargs="*", help="the question; omit to read from stdin")
    parser.add_argument("--limit", type=int, default=5, help="passages to retrieve (default 5)")
    parser.add_argument(
        "--generated",
        action="store_true",
        help="let a model phrase the answer (needs an API key; falls back to his words)",
    )
    parser.add_argument("--no-sources", action="store_true", help="print only the answer")
    args = parser.parse_args(argv)

    question = " ".join(args.question).strip()
    if not question:
        question = input("question: ").strip()
    if len(question) < 3:
        print("question is too short", file=sys.stderr)
        return 2

    service = ChatService()
    answer = service.ask(
        AskRequest(question=question, limit=args.limit, mode="generated" if args.generated else "extractive")
    )

    print()
    print(answer.answer)
    print()
    if not answer.grounded:
        print(f"declined: {answer.note or 'no supporting passage'}")
        return 0

    print(f"confidence {answer.confidence:.0%}   mode {answer.mode}")
    if answer.note:
        print(f"note: {answer.note}")
    if not args.no_sources:
        print()
        seen: set[str] = set()
        for item in answer.evidence:
            if item.doc_id in seen:
                continue
            seen.add(item.doc_id)
            print(f"  {item.date}  {item.title}")
            print(f"            {item.citation.source_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
