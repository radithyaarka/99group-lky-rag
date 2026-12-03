from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build_corpus():
    return _load("build_corpus")


def test_letterhead_is_split_on_the_date(build_corpus):
    text = (
        "TRANSCRIPT OF SPEECH BY THE PRIME MINISTER, MR. LEE KUAN YEW,\n"
        "AT THE OPENING OF EVERTON PARK HOUSING ESTATE\n"
        "ON 8TH NOVEMBER, 1965.\n"
        "Mr. Chairman and Friends, It is always a problem when you have a mixed gathering "
        "like this because you are talking to three or four different audiences at once, and "
        "each of them hears something different from what you meant to say to them. " * 4
    )
    head, body = build_corpus.split_letterhead(text)
    assert "EVERTON PARK" in head
    assert body.startswith("Mr. Chairman")


def test_letterhead_split_survives_a_single_block(build_corpus):
    """A document with no line breaks must still yield a title and a body."""
    prose = " ".join(
        f"Sentence {index} argues that the trade union movement must stay out of politics."
        for index in range(14)
    )
    text = (
        "SPEECH BY THE PRIME MINISTER, MR. LEE KUAN YEW, AT THE OPENING OF THE "
        "SINGAPORE CONFERENCE HALL ON 15TH OCTOBER, 1965. " + prose
    )
    head, body = build_corpus.split_letterhead(text)
    assert "SINGAPORE CONFERENCE HALL" in head
    assert "trade union movement" in body


def test_title_drops_the_speaker_boilerplate(build_corpus):
    head = (
        "TRANSCRIPT OF A SPEECH BY THE PRIME MINISTER, MR. LEE KUAN YEW,\n"
        "AT THE OPENING CEREMONY OF EVERTON PARK HOUSING ESTATE ON 8TH NOVEMBER, 1965."
    )
    title = build_corpus.derive_title(head, "body " * 60, "speech", "unknown-id")
    assert "LEE KUAN YEW" not in title.upper()
    assert "EVERTON PARK" in title.upper()


def test_title_override_wins(build_corpus):
    title = build_corpus.derive_title("anything", "body", "speech", "lky19900831")
    assert title == build_corpus.TITLE_OVERRIDES["lky19900831"]


def test_cleaning_restores_apostrophes(build_corpus):
    cleaned = build_corpus.clean_text("Singapore\ufffds people and the People\ufffds Association")
    assert "Singapore's" in cleaned
    assert "\ufffd" not in cleaned


def test_cleaning_strips_filing_codes(build_corpus):
    cleaned = build_corpus.clean_text("02-1\\90\\05\\24 SPEECH BY THE PRIME MINISTER")
    assert not cleaned.startswith("02-1")


def test_chunking_respects_sentence_boundaries(build_corpus):
    body = " ".join(f"This is sentence number {index} about housing policy." for index in range(80))
    chunks = build_corpus.chunk_document("testdoc", body)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["text"].endswith(".")


def test_chunking_keeps_chunks_within_bounds(build_corpus):
    body = " ".join(f"Sentence {index} discusses the economy in some detail." for index in range(120))
    chunks = build_corpus.chunk_document("testdoc", body)
    assert all(chunk["words"] <= build_corpus.MAX_CHUNK_WORDS + 40 for chunk in chunks)


def test_cleaning_strips_tables_lifted_from_the_pdf(build_corpus):
    """A table is one cell per line, so quoting it as a sentence is wrong."""
    text = (
        "He argued that the mother tongue must be kept.\n"
        "Table IV\n"
        "DISTRIBUTION OF CHINESE PUPILS BY LANGUAGE\n"
        "Year Dialect Mandarin\n"
        "1980\n64.4\n25.9\n"
        "Source:  Ministry of Education\n"
        "The policy worked because parents saw the value in it."
    )
    cleaned = build_corpus.clean_text(text)
    assert "64.4" not in cleaned
    assert "DISTRIBUTION OF CHINESE PUPILS" not in cleaned
    assert "mother tongue must be kept" in cleaned
    assert "parents saw the value" in cleaned


def test_caption_without_a_closing_marker_is_left_alone(build_corpus):
    """Without a closing marker the range is unknowable, so nothing is deleted."""
    text = "He spoke about it afterwards.\nTable I\nJapan\n(1977)\n27.9%\nAnd then he left."
    cleaned = build_corpus.clean_text(text)
    assert "He spoke about it afterwards." in cleaned
    assert "And then he left." in cleaned


def test_time_below_the_date_is_not_part_of_the_body(build_corpus):
    """Some letterheads put the time after the date; quoting "AT 6.30 PM" is wrong."""
    prose = " ".join(
        f"Sentence {index} explains why the cadets were chosen from so many applicants."
        for index in range(14)
    )
    text = (
        "SPEECH BY PRIME MINISTER MR LEE KUAN YEW\n"
        "AT THE SAFTI MILITARY INSTITUTE GROUND-BREAKING CEREMONY ON 9 JUNE 1990\n"
        "AT 6.30 PM\n"
        "AT THE SINGAPORE BOTANIC GARDENS\n" + prose
    )
    head, body = build_corpus.split_letterhead(text)
    assert "6.30 PM" in head or "6.30 PM" not in body
    assert body.startswith("Sentence 0")
    assert "BOTANIC GARDENS" not in body


def test_kind_detection(build_corpus):
    assert build_corpus.derive_kind("PRESS CONFERENCE HELD IN BONN", "") == "press conference"
    assert build_corpus.derive_kind("TEXT OF AN INTERVIEW WITH THE PRIME MINISTER", "") == "interview"
    assert build_corpus.derive_kind("SPEECH BY THE PRIME MINISTER", "") == "speech"


def test_built_corpus_is_consistent():
    import json

    docs = [
        json.loads(line)
        for line in (ROOT / "corpus" / "speeches.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunks = [
        json.loads(line)
        for line in (ROOT / "corpus" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunk_counts: dict[str, int] = {}
    for chunk in chunks:
        chunk_counts[chunk["doc_id"]] = chunk_counts.get(chunk["doc_id"], 0) + 1

    for doc in docs:
        assert doc["chunk_count"] == chunk_counts[doc["id"]]
        assert doc["title"]
        assert doc["source_url"].endswith(".pdf")
        assert doc["date"][:4].isdigit()

    assert sum(chunk_counts.values()) == len(chunks)
