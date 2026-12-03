"""Download Lee Kuan Yew speech transcripts from the National Archives of Singapore.

The archive publishes one PDF per record at a predictable URL:
https://www.nas.gov.sg/archivesonline/data/pdfdoc/{slug}.pdf

This script only fetches. It writes corpus/raw.jsonl with the extracted text and
the provenance fields, and leaves every cleaning and chunking decision to
scripts/build_corpus.py so the pipeline stays reproducible without the network.
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.nas.gov.sg/archivesonline/data/pdfdoc/"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "corpus" / "raw.jsonl"

# Slugs are yyyymmdd, with a trailing letter when the archive holds more than one
# record for the day. The list comes from the archive's speech index.
SLUGS = [
    "lky19591208",
    "lky19651015",
    "lky19651108",
    "lky19651211c",
    "lky19660825a",
    "lky19661227",
    "lky19670619",
    "lky19680915",
    "lky19700110b",
    "lky19700906b",
    "lky19700909b",
    "lky19700913",
    "lky19700925b",
    "lky19700929",
    "lky19721013",
    "lky19780531a",
    "lky19790707",
    "lky19800326",
    "lky19800421",
    "lky19800520a",
    "lky19800628",
    "lky19800815",
    "lky19800922",
    "lky19801113b",
    "lky19801129",
    "lky19880414c",
    "lky19891003",
    "lky19900216",
    "lky19900516",
    "lky19900524",
    "lky19900601a",
    "lky19900609",
    "lky19900630",
    "lky19900717",
    "lky19900811",
    "lky19900829",
    "lky19900831",
    "lky19901006",
    "lky19901008",
    "lky19911026",
    "lky19950205",
    "lky19950806",
    "lky19951016",
    "lky19951020",
]

DELAY_SECONDS = 1.0
MIN_CHARS = 1500


def extract_text(pdf_bytes: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def fetch(slug: str) -> tuple[bytes, str]:
    url = BASE + slug + ".pdf"
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (LKY RAG corpus build)"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read(), url


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    skipped: list[tuple[str, str]] = []

    for index, slug in enumerate(SLUGS, start=1):
        try:
            pdf_bytes, url = fetch(slug)
            if not pdf_bytes.startswith(b"%PDF"):
                skipped.append((slug, "response was not a PDF"))
                continue
            text = extract_text(pdf_bytes)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            skipped.append((slug, f"{type(exc).__name__}: {exc}"))
            continue
        except Exception as exc:  # noqa: BLE001 - one broken PDF must not stop the build
            skipped.append((slug, f"{type(exc).__name__}: {exc}"))
            continue
        finally:
            time.sleep(DELAY_SECONDS)

        if len(text.strip()) < MIN_CHARS:
            skipped.append((slug, f"only {len(text.strip())} characters; likely a scan without a text layer"))
            continue

        kept.append({"id": slug, "source_url": url, "raw_text": text})
        print(f"[{index:>2}/{len(SLUGS)}] {slug:<16} {len(text):>7} chars")

    with OUT.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nfetched {len(kept)} records -> {OUT}")
    for slug, reason in skipped:
        print(f"  skipped {slug}: {reason}")
    return 0 if len(kept) >= 30 else 1


if __name__ == "__main__":
    raise SystemExit(main())
