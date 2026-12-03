"""Ask the archive a question from the terminal.

Reads one question per line, so a follow-up can refer to the previous answer.
"""

from __future__ import annotations

import argparse
import sys

from .models import AskRequest, Turn
from .service import ChatService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lkyrag",
        description="Ask Lee Kuan Yew a question, answered from his archived speeches, 1959-1995.",
    )
    parser.add_argument("question", nargs="*", help="the question; omit to type questions interactively")
    parser.add_argument("--limit", type=int, default=5, help="passages to retrieve (default 5)")
    parser.add_argument(
        "--extractive",
        action="store_true",
        help="quote his own sentences instead of letting a model answer in his voice",
    )
    parser.add_argument("--no-sources", action="store_true", help="print only the answer")
    args = parser.parse_args(argv)

    service = ChatService()
    mode = "extractive" if args.extractive else "generated"
    history: list[Turn] = []

    if not args.extractive and not service.stats().llm_available:
        print("no API key: answering with his own words (see .env.example)", file=sys.stderr)

    def answer_one(question: str) -> None:
        answer = service.ask(AskRequest(question=question, limit=args.limit, mode=mode, history=history))
        print()
        print(answer.answer)
        print()
        if not answer.grounded:
            print(f"declined: {answer.note or 'no supporting passage'}")
            return
        print(f"confidence {answer.confidence:.0%}   mode {answer.mode}"
              + (f"   model {answer.model}" if answer.model else ""))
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
        history.append(Turn(question=question, answer=answer.answer))
        del history[:-6]

    question = " ".join(args.question).strip()
    if question:
        if len(question) < 3:
            print("question is too short", file=sys.stderr)
            return 2
        answer_one(question)
        return 0

    print("Lee Kuan Yew, from the archive. Empty line or Ctrl-D to stop.", file=sys.stderr)
    while True:
        try:
            line = input("question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            return 0
        if len(line) >= 3:
            answer_one(line)


if __name__ == "__main__":
    raise SystemExit(main())
