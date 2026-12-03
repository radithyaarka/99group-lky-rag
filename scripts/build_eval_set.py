"""Build a labelled evaluation set from the corpus.

Two kinds of question:

  * answerable -- written against a specific speech, with the doc_id recorded as
    ground truth. These measure whether retrieval finds the right record, not
    whether a model can write prose.
  * unanswerable -- topics the corpus genuinely does not cover. A grounded bot
    must decline these; a bot that always answers fails them.

The questions are written by hand so they use natural wording rather than the
corpus's own phrasing, which is what makes the retrieval number meaningful.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "questions.jsonl"

# (question, expected_doc_id, why this record answers it)
ANSWERABLE: list[tuple[str, str, str]] = [
    (
        "Why did Lee Kuan Yew think English should be Singapore's working language?",
        "lky19780531a",
        "The Malay Teachers' Union seminar is where he set out the English-medium argument.",
    ),
    (
        "What did he say about the role of the press and foreign newspapers in Singapore?",
        "lky19880414c",
        "Address to the American Society of Newspaper Editors, his fullest statement on the press.",
    ),
    (
        "How did he describe the early days of National Service and the SAFTI officer cadets?",
        "lky19900609",
        "Ground-breaking ceremony at SAFTI, where he recounts the first 300 cadets.",
    ),
    (
        "What did he say about the People's Association and its grassroots work?",
        "lky19801129",
        "20th anniversary rally of the People's Association.",
    ),
    (
        "What does he say about the threat of communism in the trade unions?",
        "lky19651015",
        "Opening of Trade Union House, 1965.",
    ),
    (
        "What was his argument about bilingualism and the mother tongue?",
        "lky19780531a",
        "The same seminar sets out the bilingual policy reasoning.",
    ),
    (
        "How did he explain the need for a strong defence and the volunteer corps?",
        "lky19651108",
        "Everton Park speech, where he argues survival requires the Volunteer Corps.",
    ),
    (
        "What did he say about the separation from Malaysia and the years of merger?",
        "lky19660825a",
        "National Day celebration dinner, Geylang Serai, 1966.",
    ),
    (
        "What did he say about Singapore's relations with China and the visit to Beijing?",
        "lky19801113b",
        "Interview in Beijing with David Bonavia.",
    ),
    (
        "What did he say about the need to restructure the economy and work attitudes?",
        "lky19800815",
        "Tanjong Pagar National Day celebration, 1980.",
    ),
    (
        "How did he describe the university and the need for graduate education?",
        "lky19670619",
        "Convocation dinner of the University of Singapore.",
    ),
    (
        "What did he say about the Speak Mandarin Campaign and Chinese dialects?",
        "lky19891003",
        "Launch of the Speak Mandarin Campaign, 1989.",
    ),
    (
        "What did he say about law and the legal profession in Singapore?",
        "lky19900831",
        "Opening of the Academy of Law.",
    ),
    (
        "What did he say about the Soviet Union and its leadership?",
        "lky19900216",
        "Dinner in honour of Nikolai Ryzhkov.",
    ),
    (
        "How did he describe the People's Action Party's anniversary and its members?",
        "lky19900630",
        "People's Association 30th anniversary concert.",
    ),
    (
        "What did he say about the value of education and teachers for nation-building?",
        "lky19661227",
        "Seminar on education and nation-building, 1966.",
    ),
    (
        "What did he say about Raffles Institution and his own schooling?",
        "lky19900717",
        "Raffles Institution fund-raising dinner.",
    ),
    (
        "How did he argue that Singapore must earn its living through trade and investment?",
        "lky19900601a",
        "Round-table with businessmen in Stuttgart.",
    ),
]

# Topics the archive of 43 transcripts does not cover. A correct answer declines.
UNANSWERABLE: list[tuple[str, str]] = [
    ("What did Lee Kuan Yew say about cryptocurrency regulation?", "Predates the topic entirely."),
    ("How did he plan to handle climate change adaptation?", "Not covered in these transcripts."),
    ("What was his opinion on the 2011 general election result?", "Corpus ends in 1995."),
    ("What did he say about social media and online falsehoods?", "Predates social media."),
    ("How did he propose to regulate ride-hailing companies?", "Predates the industry."),
    ("What did he say about Singapore's COVID-19 response?", "Long after the corpus ends."),
    ("What did he think about electric vehicles?", "Not covered in these transcripts."),
]


def main() -> int:
    rows: list[dict] = []
    for question, doc_id, note in ANSWERABLE:
        rows.append(
            {
                "id": f"a{len(rows) + 1:02d}",
                "question": question,
                "answerable": True,
                "expected_doc_ids": [doc_id],
                "note": note,
            }
        )
    for question, note in UNANSWERABLE:
        rows.append(
            {
                "id": f"u{len(rows) + 1:02d}",
                "question": question,
                "answerable": False,
                "expected_doc_ids": [],
                "note": note,
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} questions ({len(ANSWERABLE)} answerable, {len(UNANSWERABLE)} unanswerable) -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
