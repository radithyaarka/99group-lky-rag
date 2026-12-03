"""Turn the raw NAS transcripts into a clean, chunked, retrievable corpus.

Every document opens with a letterhead: a filing code, the occasion, the speaker,
and the venue/date, all in capitals. The prose body follows. Three things depend
on splitting those correctly:

  * the title becomes the citation a reader sees next to an answer,
  * the letterhead must not be indexed, or it dominates every BM25 match because
    "speech by the prime minister" repeats in all 43 documents,
  * a chunk must start and end at a sentence boundary, or an answer quotes half
    a thought and the reader cannot check it.

Outputs corpus/speeches.jsonl (documents) and corpus/chunks.jsonl (retrieval units).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "corpus" / "raw.jsonl"
OUT_DOCS = ROOT / "corpus" / "speeches.jsonl"
OUT_CHUNKS = ROOT / "corpus" / "chunks.jsonl"

MIN_DOC_CHARS = 1500
TARGET_CHUNK_WORDS = 170
MAX_CHUNK_WORDS = 240
MIN_CHUNK_WORDS = 45

# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

# Typographic quotes are normalised to ASCII. The tokenizer, the BM25 index and
# the JSON API all behave better with one representation, and a reader cannot
# tell the difference in a citation.
SMART_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "…": ".", "\ufffd": "'"})

INTERNAL_FILENAME = re.compile(r"lky[\\/]\d{4}[\\/]lky[\dA-Za-z]+\.(?:doc|DOC)", re.IGNORECASE)
PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,3}\s*$", re.MULTILINE)
# Filing codes: "02-1\90\05\24", "02/80/05/30", "02-1.90\06\01", "02-2/95/10/16".
FILING_CODE = re.compile(
    r"^\s*(?:\d{1,2}\s*[-–.]?\s*)?\d{0,2}\s*[-–./\\]\s*\d{2,4}\s*(?:[-–./\\]\s*\d{1,2}\s*){0,3}(?=\s*[A-Z])",
    re.MULTILINE,
)
RELEASE_LINE = re.compile(r"^\s*Release No\.?:?[^\n]*$", re.MULTILINE | re.IGNORECASE)
EMBARGO_LINE = re.compile(
    r"^\s*(?:FOR RECORD\s*[-–:]?\s*NOT FOR DISTRIBUTION|EMBARGOED[^\n]*)\s*$", re.MULTILINE | re.IGNORECASE
)
# Transcription annotations from the original stenographer. They are editorial
# notes about the document, not Lee Kuan Yew's words, so quoting them as his is
# wrong even though they sit inside the text.
STENOGRAPHER_NOTE = re.compile(
    r"\[\s*(?:this\s+para(?:graph)?\s+was\s+not\s+read"
    r"|para(?:graph)?\s+not\s+read"
    r"|applause"
    r"|laughter"
    r"|interruption"
    r"|translation[^\]]*"
    r"|in\s+(?:malay|chinese|tamil|english)[^\]]*"
    r"|opening remarks[^\]]*"
    r"|off\s+the\s+record[^\]]*"
    r"|not\s+for\s+distribution[^\]]*"
    r"|(?:start|end)\s+of\s+foot\s*note"
    r"|foot\s*note[^\]]*"
    r")\s*\]",
    re.IGNORECASE,
)

# Scanner damage that the archive's own OCR left in the text. Found by looking for
# words with shapes English cannot produce (no vowel, a triple letter, a doubled
# final consonant) rather than by guessing, so the list is short and every entry is
# a real defect:
#   "wlll"/"willl" -> will (a triple ell from a smudged i)
#   "administrative digits" -> abilities (digits/abilities confusion, the one that
#      reached a generated answer and made it nonsense)
# Acronyms that look impossible but are correct (CCCs, GATT, MNCs, FSBC, LBKM, SMPH)
# are deliberately absent. A word-level fix is preferred to a sentence-level one so
# the quotation stays otherwise verbatim.
OCR_FIXES: tuple[tuple[str, str], ...] = (
    (r"\bwlll\b", "will"),
    (r"\bwilll\b", "will"),
    (r"\badministrative digits\b", "administrative abilities"),
)


def fix_ocr(text: str) -> str:
    """Repair the scanner damage a reader would otherwise read as his words."""
    for pattern, replacement in OCR_FIXES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def strip_tables(text: str) -> str:
    """Drop tables lifted out of the PDF as one cell per line.

    A table is not a sentence, so quoting one as his words is wrong even though it
    sits inside the transcript. Each table is announced by a "Table N" caption and
    closed by its source line or the internal filename that ends the page, which
    makes the range explicit. A caption with no closing marker before the next
    caption is left alone: the range cannot be established, and deleting prose is
    worse than keeping a stray table.
    """
    lines = text.split("\n")
    caption = re.compile(r"^\s*Table\s+(?:[IVXLC]+|\d+)\s*$", re.IGNORECASE)
    closing = re.compile(r"^\s*(?:Sources?\s*:|lky[\\/]\d{4}[\\/])", re.IGNORECASE)

    drop = [False] * len(lines)
    index = 0
    while index < len(lines):
        if not caption.match(lines[index]):
            index += 1
            continue
        end = index + 1
        while end < len(lines) and not closing.match(lines[end]) and not caption.match(lines[end]):
            end += 1
        if end >= len(lines) or not closing.match(lines[end]):
            index = end
            continue
        for position in range(index, end + 1):
            drop[position] = True
        index = end + 1

    return "\n".join(line for position, line in enumerate(lines) if not drop[position])


# Speaker labels in the transcript of a Q&A, press conference or interview. The
# label itself is not his words, and the question that carries one belongs to the
# interviewer: quoting "Question : Could I start the ball rolling..." as Lee Kuan
# Yew is wrong. Both are removed; answers keep their text.
SPEAKER_LABEL = re.compile(
    r"(?:^|\n)[ \t]*(?:"
    r"Question(?:er)?|Q|A|PM|Prime\s+Minister|Mr\.?\s+Lee|LKY|"
    r"Interviewer|Press|Voice|Davies|Bonavia|Derek|David|Mr\s+Derek|Mr\s+Bonavia|"
    r"Moderator|Chairman|Audience|Delegate"
    r")[ \t]*:[ \t]*",
    re.IGNORECASE,
)
# A question is the label plus the interrogative sentence that follows it. It runs
# until the next label, so the answer that follows is left untouched.
QUESTION_LABEL = re.compile(
    r"(?:^|\n)[ \t]*(?:Question(?:er)?|Q|Interviewer|Press|Voice|Moderator|Chairman|"
    r"Audience|Delegate)[ \t]*:[ \t]*",
    re.IGNORECASE,
)


def strip_interviewer_questions(text: str) -> str:
    """Remove the interviewer's questions from a Q&A transcript.

    In a Q&A every other turn belongs to the interviewer. Those turns are inside the
    document, so without this they get indexed and quoted as his own words ("Question :
    Could I start the ball rolling about China and Africa?"). The answer after the
    label is his, so the cut stops at the next speaker label.
    """
    pieces: list[str] = []
    position = 0
    for match in QUESTION_LABEL.finditer(text):
        if match.start() < position:
            continue
        pieces.append(text[position: match.start()])
        # Skip the question: everything up to the next speaker label.
        following = SPEAKER_LABEL.search(text, match.end())
        position = following.start() if following else len(text)
    pieces.append(text[position:])
    return "".join(pieces)


def strip_speaker_labels(text: str) -> str:
    """Drop the remaining labels (his own turns) but keep the words after them."""
    return SPEAKER_LABEL.sub(lambda m: "\n" if m.group(0).startswith("\n") else "", text)


def strip_page_numbers(text: str) -> str:
    """A page number left at the head of a line, e.g. "7 But there must continue...".

    Only a short number at the very start of a line followed by a capital and a long
    run of words is treated this way, so "1965 was the year..." survives: a year is
    four digits, and the guard also rejects a line that is mostly figures.
    """
    lines = []
    for line in text.split("\n"):
        match = re.match(r"^\s*(\d{1,3})\s+([A-Z].*)$", line)
        if match and int(match.group(1)) <= 400 and len(match.group(2).split()) >= 6:
            line = match.group(2)
        lines.append(line)
    return "\n".join(lines)


def clean_text(raw: str) -> str:
    text = raw.translate(SMART_QUOTES).replace("\x00", " ")
    text = text.replace("\f", "\n").replace("\r\n", "\n").replace("\r", "\n")
    # Before the internal filename is stripped: it is what closes a table block.
    text = strip_tables(text)
    text = strip_interviewer_questions(text)
    text = strip_speaker_labels(text)
    text = INTERNAL_FILENAME.sub("", text)
    text = PAGE_NUMBER_LINE.sub("", text)
    text = EMBARGO_LINE.sub("", text)
    text = FILING_CODE.sub("", text)
    text = RELEASE_LINE.sub("", text)
    text = STENOGRAPHER_NOTE.sub(" ", text)
    text = fix_ocr(text)
    text = strip_page_numbers(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # PDF extraction hard-wraps mid-sentence; rejoin what is obviously one sentence.
    text = re.sub(r"(?<=[a-z,;:])\n(?=[a-z(])", " ", text)
    text = re.sub(r"(?<=[a-z,\-])\n(?=[A-Z][a-z])", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Letterhead / body split
# ---------------------------------------------------------------------------

# A letterhead always ends with a date, in one of four shapes the archive uses.
DATE_ANCHOR = re.compile(
    r"(?:\b\d{1,2}(?:ST|ND|RD|TH)?\s+(?:DAY\s+OF\s+)?"
    r"(?:JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\b"
    r"|\b\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)\b)"
    r"[^\n]{0,60}?\b\d{2,4}\b",
    re.IGNORECASE,
)


def _drop_leading_letterhead(body: str) -> str:
    """Remove the time, venue and title lines that follow the date in some letterheads.

    When the date is the last line of the letterhead those lines are already in the
    head. Some records put them after it instead ("AT 6.30 PM", "AT THE KALLANG
    THEATRE AT 8.40 PM", or the shouted title of the talk). They are unpunctuated
    and either open with a clock time or are set in capitals, which is what tells
    them from the first sentence of prose. Only the first few lines are inspected,
    and a line that ends a sentence is never removed.
    """
    lines = body.split("\n")
    removed = 0
    for position, line in enumerate(lines[:3]):
        stripped = line.strip()
        if not stripped:
            removed = position + 1
            continue
        clock = re.match(
            r"^\s*(?:,?\s*)?(?:AT\s+)?\d{1,2}[.:]\d{2}\s*(?:AM|PM|A\.M\.|P\.M\.)(?![A-Za-z])",
            stripped,
            re.IGNORECASE,
        )
        shouted = (
            stripped.upper() == stripped
            and len(stripped.split()) <= 14
            and not stripped.endswith((".", "?", "!", ";", ":"))
        )
        if not (clock or shouted):
            break
        removed = position + 1
    if not removed:
        return body.strip()
    return "\n".join(lines[removed:]).strip()


def split_letterhead(text: str) -> tuple[str, str]:
    """Return (letterhead, body), anchored on the date that closes the letterhead.

    Scanning for a date is far more reliable than guessing from capitalisation:
    the archive writes the venue and the date on the same line in most records,
    and the prose that follows starts a new line.

    If the date line and the first sentence of prose share a line (which happens
    when a document is pasted into a single block), the line is split at the
    sentence start rather than discarding the prose with the letterhead.

    The time and venue are sometimes written below the date instead of above it,
    so the body starts with leftover letterhead ("AT 6.30 PM", "AT THE KALLANG
    THEATRE AT 8.40 PM"). Those lines are not his words and are dropped here,
    where the split knows they belong to the head.
    """
    lines = text.split("\n")
    for index in range(min(len(lines), 30)):
        match = DATE_ANCHOR.search(lines[index])
        if not match:
            continue
        remainder = lines[index][match.end():].lstrip(" .;:-–")
        head = "\n".join(lines[:index] + [lines[index][: match.end()]]).strip()
        body_lines = [remainder] + lines[index + 1:]
        body = "\n".join(body_lines).strip()
        if len(body.split()) >= 60:
            body = _drop_leading_letterhead(body)
            return head, body
        break

    # No date anchor (letters, memoranda): fall back to the capitalised prefix.
    cut = 0
    for index, line in enumerate(lines[:30]):
        stripped = line.strip()
        if not stripped:
            continue
        letters = [c for c in stripped if c.isalpha()]
        upper_ratio = sum(1 for c in letters if c.isupper()) / max(len(letters), 1)
        if upper_ratio < 0.7 and len(stripped.split()) > 4:
            cut = index
            break
    head = "\n".join(lines[:cut]).strip()
    body = "\n".join(lines[cut:]).strip()
    if len(body.split()) < 60:
        return "", text.strip()
    return head, body


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

KIND_RULES: tuple[tuple[str, str], ...] = (
    (r"QUESTION\s*-?\s*AND\s*-?\s*ANSWER|Q\s*&\s*A", "interview"),
    (r"PRESS\s+CONFERENCE", "press conference"),
    (r"INTERVIEW", "interview"),
    (r"^\s*(?:FROM|TO)\s*:|LETTER", "letter"),
    (r"PRESS\s+STATEMENT|^\s*STATEMENT", "statement"),
    (r"ADDRESS", "address"),
    (r"SPEECH|TALK", "speech"),
)

# Deleted from the letterhead before it becomes a title. Ordered: the long
# phrases go first, or a partial match leaves "By the Prime Minister" behind.
SPEAKER_NOISE = (
    r"SINGAPORE\s+GOVERNMENT\s+PRESS\s+STATEMENT\s*\S*",
    r"(?:TRANSCRIPT|TEXT)\s+OF\s+(?:A\s+|AN\s+|THE\s+)?",
    r"(?:TRANSLATION|EDITED\s+EXCERPTS)\s+OF\s+(?:A\s+|AN\s+|THE\s+)?",
    r"(?:SPEECH|ADDRESS|TALK|STATEMENT|PRESS\s+CONFERENCE|INTERVIEW|LETTER)\s+(?:MADE\s+|HELD\s+|DELIVERED\s+)?BY\s+",
    r"QUESTION\s*-\s*AND\s*-\s*ANSWER\s+SESSION\s+(?:FOLLOWING\s+)?",
    r"THE\s+PRIME\s+MINISTER'S\s+(?:SPEECH\s+)?",
    r"THE\s+PRIME\s+MINISTER\b",
    r"PRIME\s+MINISTER\b",
    r"SENIOR\s+MINISTER\b",
    r"DEPUTY\s+PRIME\s+MINISTER\b",
    r"MINISTER\s+FOR\s+[A-Z\s]+?(?=,|\s+AT\b|\s+ON\b|$)",
    r"MR\.?\s+LEE\s+KUAN\s+YEW\b",
    r"MRS\.?\s+LEE\s+KUAN\s+YEW\b",
    r"LEE\s+KUAN\s+YEW\b",
    r"PF\s+SINGAPORE\b",
    r"AND\s+CHAIRMAN\s+OF\s+THE\s+PEOPLE'S\s+ASSOCIATION\b",
    r"CHAIRMAN\s+OF\s+THE\s+PEOPLE'S\s+ASSOCIATION\b",
    r"IN\s+(?:ENGLISH|MALAY|CHINESE|TAMIL)\b",
)
SPEAKER_NOISE_RE = [re.compile(pattern, re.IGNORECASE) for pattern in SPEAKER_NOISE]

TRAILING_DATE_CLAUSE = re.compile(
    r"\s*,?\s*(?:HELD\s+|DELIVERED\s+)?(?:ON|AT|IN)\s+"
    r"(?:(?:FRIDAY|SATURDAY|SUNDAY|MONDAY|TUESDAY|WEDNESDAY|THURSDAY|SAT|SUN|MON|TUE|WED|THU|FRI)\s*,?\s*)?"
    r"(?:\d{1,2}(?:ST|ND|RD|TH)?\s+(?:DAY\s+OF\s+)?[A-Za-z]+\s*,?\s*\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})"
    r"(?:\s*,?\s*(?:AT\s+)?[^,]*)?\s*\.?\s*$",
    re.IGNORECASE,
)
LEADING_PREP = re.compile(r"^(?:AT|IN|ON|TO|FOR|WITH|BY|AND|WHEN|FOLLOWING|DURING|UPON)\b[\s,]*", re.IGNORECASE)
LEADING_ARTICLE = re.compile(r"^(?:A|AN|THE)\b[\s,]*", re.IGNORECASE)
TRAILING_PUNCT = re.compile(r"[\s,;:\-–]+$")
PAREN_ASIDE = re.compile(r"\s*\((?:Opening Remarks|Translation|In Malay|In Chinese|In English)[^)]*\)\s*", re.IGNORECASE)
TRUNCATED_WORD = re.compile(r"\s+\S{1,3}$")

# Letterhead grammar, which holds for 42 of the 43 records:
#   [DOCTYPE] [SPEAKER] [AT|TO] <occasion> [ON <date>] [AT <venue>]
# So the title is what sits between the speaker clause and the date clause.
LEADING_DOCTYPE = re.compile(
    r"^\s*(?:"
    r"(?:TRANSCRIPT|TEXT)\s+OF\s+|"
    r"(?:TRANSLATION|EDITED\s+EXCERPTS)\s+OF\s+|"
    r"SINGAPORE\s+GOVERNMENT\s+PRESS\s+STATEMENT\s*\S*\s*|"
    r"(?:A\s+|AN\s+|THE\s+)?(?:SPEECH|ADDRESS|TALK|STATEMENT|LETTER|PRESS\s+CONFERENCE|INTERVIEW|"
    r"QUESTION\s*-\s*AND\s*-\s*ANSWER\s+SESSION)\s*(?:(?:MADE|HELD|DELIVERED|GIVEN)\s+)?(?:BY\s+)?"
    r")",
    re.IGNORECASE,
)
# Any reference to the speaker, with the optional role that follows the name.
SPEAKER_REF = re.compile(
    r"(?:THE\s+)?(?:DEPUTY\s+)?(?:PRIME|SENIOR)\s+MINISTER"
    r"(?:\s*,?\s*(?:(?:MR|MRS|DR)\.?\s*)?LEE\s+KUAN\s+YEW)?"
    r"(?:\s*,?\s*(?:PF\s+SINGAPORE|PRIME\s+MINISTER|SENIOR\s+MINISTER))?"
    r"(?:\s+(?:AND\s+)?CHAIRMAN\s+OF\s+THE\s+PEOPLE['’]S\s+ASSOCIATION)?"
    r"|(?:(?:MR|MRS|DR)\.?\s*)?LEE\s+KUAN\s+YEW"
    r"(?:\s*,?\s*(?:PRIME|SENIOR)\s+MINISTER)?",
    re.IGNORECASE,
)
POSSESSIVE_TAIL = re.compile(r"^\s*['’]S\s*", re.IGNORECASE)
# The document type is already reported as `kind`, so a title must not repeat it.
LEADING_KIND_NOUN = re.compile(
    r"^\s*(?:PRESS\s+INTERVIEW|PRESS\s+CONFERENCE|QUESTION\s*-\s*AND\s*-\s*ANSWER\s+SESSION|"
    r"SPEECH|ADDRESS|TALK|STATEMENT|LETTER|INTERVIEW)\s+(?=[A-Z]|AT\b|TO\b|ON\b|IN\b)",
    re.IGNORECASE,
)
MONTHS = (
    r"JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER"
    r"|JAN|FEB|MAR|APR|JUN|JUL|AUG|SEPT|SEP|OCT|NOV|DEC"
)
WEEKDAYS = r"MONDAY|TUESDAY|WEDNESDAY|THURSDAY|FRIDAY|SATURDAY|SUNDAY|MON|TUE|TUES|WED|THU|THUR|FRI|SAT|SUN"
DATE_CLAUSE = re.compile(
    rf"[\s,]+(?:ON|AT)\s+(?:(?:{WEEKDAYS})\s*,?\s*)?"
    rf"(?:\d{{1,2}}(?:ST|ND|RD|TH)?\s+(?:DAY\s+OF\s+)?(?:{MONTHS})\s*,?\s*\d{{2,4}}"
    rf"|(?:{MONTHS})\s+\d{{1,2}}\s*,?\s*\d{{2,4}}"
    rf"|\d{{1,2}}\s+(?:{MONTHS})\s+\d{{2,4}})\b",
    re.IGNORECASE,
)
TRAILING_TIME = re.compile(r"\s*,?\s*(?:AT\s+)?\d{1,2}[.:]\d{2}\s*(?:AM|PM|A\.M\.|P\.M\.)?\s*\.?\s*$", re.IGNORECASE)
LEADING_PREP = re.compile(r"^(?:AT|IN|ON|TO|FOR|WITH|BY|AND|WHEN|FOLLOWING|DURING|UPON)\b[\s,]*", re.IGNORECASE)
LEADING_ARTICLE = re.compile(r"^(?:A|AN|THE)\b[\s,]*", re.IGNORECASE)
PAREN_ASIDE = re.compile(r"\s*\((?:Opening Remarks|Translation|In Malay|In Chinese|In English)[^)]*\)\s*", re.IGNORECASE)
TRUNCATED_WORD = re.compile(r"\s+\S{1,3}$")
DANGLING_TAIL = re.compile(r"\b(?:OF|AT|IN|ON|BY|WITH|FOR|TO|AND)\s*$", re.IGNORECASE)
CONVERT_CLAUSE = (
    (re.compile(r"^(?:WHEN\s+)?(?:HE|SHE|THE\s+PRIME\s+MINISTER)\s+(?:OPENED|LAUNCHED|DECLARED\s+OPEN)\b[\s,]*", re.IGNORECASE), "Opening of "),
    (re.compile(r"^WHEN\s+", re.IGNORECASE), ""),
)

# A handful of records defeat the general rules: a press-statement header, a
# letterhead whose speaker clause carries an extra role, or a body whose first
# line is the occasion. They are hand-titled once so the rules stay simple.
TITLE_OVERRIDES = {
    "lky19591208": "Rally of teachers at the Happy World Stadium, Education Ministry",
    "lky19700925b": "Question and answer session, French Diplomatic Press Association, Paris",
    "lky19700929": "Press conference, Bonn",
    "lky19700909b": "Press conference with foreign correspondents, Lusaka",
    "lky19651015": "Opening of Trade Union House and Singapore Conference Hall, Shenton Way",
    "lky19651211c": "Speech at the Serangoon Gardens Circus",
    "lky19700906b": "Address at the University of Dar-es-Salaam",
    "lky19700913": "Press interview at the Nairobi airport",
    "lky19800628": "Opening of the seminar on the role of residents' committees",
    "lky19900831": "Opening of the Academy of Law",
    "lky19900630": "People's Association 30th anniversary concert",
    "lky19900216": "Dinner in honour of Soviet Premier Nikolai Ryzhkov",
    "lky19900516": "Dinner hosted by Turkish Prime Minister Yildirim Akbulut",
    "lky19800326": "Letter to the press on recruiting native English-speaking teachers",
    "lky19900601a": "Businessmen round-table discussion, Stuttgart",
    "lky19800922": "Interview with Derek Davies, Far Eastern Economic Review",
    "lky19801113b": "Interview with David Bonavia, Far Eastern Economic Review, Beijing",
    "lky19900524": "Banquet hosted by the Lord Mayor of London",
    "lky19901006": "Bursary awards presentation, Prophet Muhammad's Birthday Memorial Scholarship Fund Board",
    "lky19900811": "Banquet in honour of Chinese Premier Li Peng",
    "lky19900609": "Ground-breaking ceremony, SAFTI Military Institute",
    "lky19661227": "Opening of the seminar on education and nation-building",
    "lky19800520a": "Address to university staff at the Singapore Conference Hall",
}

ACRONYMS = {
    "ASEAN", "PAP", "NTUC", "SAFTI", "UOB", "DBS", "EDB", "HDB", "CPF", "MCP", "SCCCI",
    "NTU", "NUS", "SMU", "SPH", "MRT", "NATO", "SEATO", "GATT", "IMF", "UMNO", "MCA",
    "II", "III", "IV", "USA", "UK", "UN", "EEC", "AIF", "PUB",
}
LOWERCASE_WORDS = {
    "a", "an", "the", "and", "but", "or", "nor", "for", "so", "yet", "as", "at", "by",
    "in", "of", "on", "per", "to", "via", "with", "from", "into", "onto", "over",
    "upon", "than", "that", "this", "these", "those", "is", "are", "was", "were",
}
# Words that keep their capitals: places, peoples, institutions named in the archive.
PROPER = {
    "singapore", "malaysia", "malaya", "china", "japan", "india", "indonesia", "britain",
    "america", "europe", "asia", "africa", "vietnam", "kampuchea", "cambodia", "russia",
    "soviet", "australia", "canada", "germany", "france", "turkey", "beijing", "bonn",
    "paris", "london", "washington", "lusaka", "nairobi", "stuttgart", "shenton",
    "tanjong", "pagar", "geylang", "serai", "everton", "raffles", "orchid", "dover",
    "istana", "teochew", "hokkien", "cantonese", "mandarin", "malay", "tamil", "english",
    "islam", "muslim", "baden", "wuerttemberg", "dar", "salaam", "nanyang", "telok",
    "kurau", "george", "victoria", "elizabeth", "commonwealth", "suez", "sarawak",
    "shangri", "la", "bonn", "germany", "french", "davies", "bonavia", "derek",
}


def title_case(text: str) -> str:
    """Title-case an all-caps letterhead, honouring acronyms, places and particles."""
    words = text.split()
    out: list[str] = []
    for index, word in enumerate(words):
        lead = word[: len(word) - len(word.lstrip("(\"'"))]
        trail = word[len(word.rstrip(".,;:)\"'")) :]
        core = word[len(lead) : len(word) - len(trail)]
        if not core:
            out.append(word)
            continue

        bare = core.upper().strip(".")
        # Ordinals and numbers keep their digits; the suffix stays lower-case.
        if re.fullmatch(r"\d+(?:ST|ND|RD|TH|S)?\.?", core, re.IGNORECASE):
            out.append(core.lower().replace("st", "st").replace("nd", "nd") + trail
                       if not core.endswith(".") else core + trail)
            continue
        if bare in ACRONYMS:
            out.append(lead + bare + trail)
            continue
        if core.lower() in PROPER:
            out.append(lead + core.capitalize() + trail)
            continue
        if core.isupper() and core.lower() in LOWERCASE_WORDS and 0 < index < len(words) - 1:
            out.append(lead + core.lower() + trail)
            continue
        if core.isupper():
            out.append(lead + core.capitalize() + trail)
            continue
        out.append(word)

    result = " ".join(out)
    result = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: m.group(1) + m.group(2).lower(), result, flags=re.IGNORECASE)
    result = re.sub(r"\bH\.e\.", "H.E.", result, flags=re.IGNORECASE)
    result = re.sub(r"\bPm\b", "pm", result)
    return result[:1].upper() + result[1:] if result else result


def derive_kind(head: str, body: str) -> str:
    probe = head or " ".join(body.split())[:200]
    for pattern, label in KIND_RULES:
        if re.search(pattern, probe, re.IGNORECASE | re.MULTILINE):
            return label
    return "speech"


def derive_title(head: str, body: str, kind: str, doc_id: str) -> str:
    """Reduce a shouting letterhead to the occasion, the way a citation needs it.

    The grammar is regular enough to follow directly:

        [DOCTYPE] [SPEAKER] [AT|TO] <occasion> [ON <date>] [AT <venue>]

    so the title is the occasion: strip the document-type prefix, delete the
    speaker clause as a unit, then cut everything from the date clause onward.
    Deleting inside a clause instead of whole clauses is what produces orphans
    like a trailing "of" with nothing after it.
    """
    if doc_id in TITLE_OVERRIDES:
        return TITLE_OVERRIDES[doc_id]
    if kind == "letter":
        return _title_from_body(body)

    flat = PAREN_ASIDE.sub(" ", " ".join(head.split()))

    for _ in range(3):
        stripped = LEADING_DOCTYPE.sub("", flat)
        if stripped == flat:
            break
        flat = stripped

    # Delete the speaker clause and, if the letterhead used the possessive form
    # ("THE PRIME MINISTER'S SPEECH"), the orphaned possessive it leaves behind.
    flat = SPEAKER_REF.sub(" ", flat)
    flat = POSSESSIVE_TAIL.sub(" ", flat)

    match = DATE_CLAUSE.search(flat)
    if match and match.start() > 10:
        flat = flat[: match.start()]

    # A trailing clock time, e.g. "AT 6.30 PM". The word boundary matters: without
    # it the "at" inside "FESTIVAL AT MANDARIN HOTEL" is eaten as a time prefix.
    flat = re.sub(r"\s*,?\s*\bAT\s+\d{1,2}[.:]\d{2}\s*(?:AM|PM|A\.M\.|P\.M\.)?\s*\.?\s*$", "", flat, flags=re.IGNORECASE)
    flat = LEADING_KIND_NOUN.sub("", flat)
    flat = re.sub(r"^\s*(?:BY|OF|FROM|AT|IN|ON|TO|FOR|WITH|AND)\b[\s,]*", "", flat, flags=re.IGNORECASE)

    for pattern, replacement in CONVERT_CLAUSE:
        flat = pattern.sub(replacement, flat)
    for _ in range(3):
        before = flat
        flat = LEADING_PREP.sub("", flat)
        flat = LEADING_ARTICLE.sub("", flat)
        flat = re.sub(r"\s+", " ", flat).strip(" ,;:-–.")
        if flat == before:
            break

    flat = re.sub(r"\s*,\s*,+", ", ", flat)
    flat = DANGLING_TAIL.sub("", flat).strip(" ,;:-–.")
    flat = TRUNCATED_WORD.sub("", flat).strip(" ,;:-–.")
    flat = re.sub(r"\s{2,}", " ", flat)

    if len(flat.split()) < 3:
        flat = _title_from_body(body)
    if len(flat) > 170:
        flat = _clip_at_clause(flat, 170)
    return title_case(flat).strip(" .,-–") or kind.capitalize()


def _clip_at_clause(text: str, limit: int) -> str:
    """Truncate to `limit` characters, preferring a clause boundary.

    The letterhead is still shouting in capitals at this point, so the search has
    to be case-insensitive; a case-sensitive match silently falls through to a
    mid-word cut and leaves titles ending in "At".
    """
    clipped = text[:limit]
    lowered = clipped.lower()
    best = ""
    for separator in ("; ", ", ", " and ", " at ", " in "):
        position = lowered.rfind(separator)
        if position > len(best) and len(clipped[:position].split()) >= 3:
            best = clipped[:position]
    return best or clipped.rsplit(" ", 1)[0]


def _title_from_body(body: str) -> str:
    """Letters and memoranda have no letterhead; lead with what they announce."""
    to_line = re.search(r"^\s*To\s*:\s*(.+)$", body, re.MULTILINE | re.IGNORECASE)
    first = " ".join(body.split())
    first = re.sub(r"^(?:From|To)\s*:[^.]*\.\s*", "", first, flags=re.IGNORECASE)
    sentence = re.split(r"(?<=[.!?])\s", first, maxsplit=1)[0]
    if to_line:
        return f"Letter to {to_line.group(1).strip()}: {sentence[:110]}"
    return sentence[:150]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

ABBREVIATIONS = (
    "Mr", "Mrs", "Ms", "Dr", "St", "No", "Co", "Ltd", "Inc", "Govt", "Dept", "etc",
    "vs", "Jr", "Sr", "Hon", "Maj", "Col", "Gen", "Lt", "Capt", "Prof", "Rev", "Sgt",
    "Fig", "Vol", "Ch", "pp", "p",
)


def split_sentences(text: str) -> list[str]:
    protected = text
    for abbreviation in ABBREVIATIONS:
        protected = re.sub(rf"\b({abbreviation})\.", r"\1<DOT>", protected)
    protected = re.sub(r"\b([A-Z])\.(?=[A-Z])", r"\1<DOT>", protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)

    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in parts]
    return [s for s in sentences if s]


def join_split_sentences(sentences: list[str]) -> list[str]:
    """Reattach a sentence that a paragraph break cut in half.

    The PDF puts a blank line mid-sentence often enough that treating each paragraph
    as its own set of sentences leaves fragments: "trust decides whether in the next
    ten years..." reads as a sentence of its own and, quoted, begins in the middle of
    a thought. A fragment is recognisable because it opens with a lower-case letter
    and follows a sentence that has not ended yet.
    """
    joined: list[str] = []
    for sentence in sentences:
        stripped = sentence.strip()
        if not stripped:
            continue
        opens_lower = stripped[0].islower()
        if joined and opens_lower and not joined[-1].rstrip().endswith((".", "?", "!", ":")):
            joined[-1] = f"{joined[-1].rstrip()} {stripped}"
        elif joined and opens_lower and joined[-1].rstrip().endswith((",", "and", "but", "or")):
            joined[-1] = f"{joined[-1].rstrip()} {stripped}"
        else:
            joined.append(stripped)
    return joined


def chunk_document(doc_id: str, body: str) -> list[dict]:
    """Pack whole sentences into ~TARGET_CHUNK_WORDS chunks.

    One sentence of overlap is carried into the next chunk. Speeches are
    rhetorical: the evidence for a claim usually sits in the sentence after it,
    so a hard cut on word count silently separates them.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    sentences: list[str] = []
    for paragraph in paragraphs:
        sentences.extend(split_sentences(paragraph))
    sentences = join_split_sentences(sentences)

    chunks: list[dict] = []
    current: list[str] = []
    words = 0
    index = 0

    def flush(carry_last: bool) -> None:
        nonlocal current, words, index
        if not current:
            return
        text = " ".join(current).strip()
        if text:
            chunks.append(
                {
                    "chunk_id": f"{doc_id}-{index:02d}",
                    "doc_id": doc_id,
                    "index": index,
                    "text": text,
                    "words": len(text.split()),
                }
            )
            index += 1
        current = current[-1:] if (carry_last and len(current) > 1) else []
        words = sum(len(s.split()) for s in current)

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current and words + sentence_words > MAX_CHUNK_WORDS:
            flush(carry_last=True)
        current.append(sentence)
        words += sentence_words
        if words >= TARGET_CHUNK_WORDS:
            flush(carry_last=True)

    if current:
        tail = " ".join(current).strip()
        if len(tail.split()) >= MIN_CHUNK_WORDS or not chunks:
            flush(carry_last=False)
        else:
            chunks[-1]["text"] = f"{chunks[-1]['text']} {tail}"
            chunks[-1]["words"] = len(chunks[-1]["text"].split())

    return chunks


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def slug_date(slug: str) -> str:
    return date(int(slug[3:7]), int(slug[7:9]), int(slug[9:11])).isoformat()


def build() -> tuple[list[dict], list[dict], list[tuple[str, str]]]:
    docs: list[dict] = []
    chunks: list[dict] = []
    skipped: list[tuple[str, str]] = []

    for line in RAW.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = clean_text(row["raw_text"])
        if len(text) < MIN_DOC_CHARS:
            skipped.append((row["id"], f"only {len(text)} usable characters"))
            continue

        head, body = split_letterhead(text)
        probe = head.upper()
        if "VICE-PRESIDENT" in probe or re.search(r"SPEECH BY THE (?:PRESIDENT|MINISTER FOR)", probe):
            skipped.append((row["id"], f"not delivered by Lee Kuan Yew: {head[:60]}"))
            continue

        kind = derive_kind(head, body)
        doc_chunks = chunk_document(row["id"], body)
        if not doc_chunks:
            skipped.append((row["id"], "no usable chunk after sentence splitting"))
            continue

        docs.append(
            {
                "id": row["id"],
                "kind": kind,
                "title": derive_title(head, body, kind, row["id"]),
                "date": slug_date(row["id"]),
                "source_url": row["source_url"],
                "char_count": len(text),
                "word_count": len(body.split()),
                "chunk_count": len(doc_chunks),
            }
        )
        chunks.extend(doc_chunks)

    return docs, chunks, skipped


def main() -> int:
    docs, chunks, skipped = build()

    with OUT_DOCS.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with OUT_CHUNKS.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    sizes = [c["words"] for c in chunks]
    kinds = Counter(d["kind"] for d in docs)
    decades = Counter(d["date"][:3] + "0s" for d in docs)
    print(f"documents: {len(docs)}   chunks: {len(chunks)}   body words: {sum(d['word_count'] for d in docs):,}")
    print(f"chunk words  min {min(sizes)}  median {sorted(sizes)[len(sizes) // 2]}  max {max(sizes)}")
    print("kinds:", dict(kinds))
    print("decades:", dict(sorted(decades.items())))
    for slug, reason in skipped:
        print(f"  skipped {slug}: {reason}")
    return 0 if len(docs) >= 30 else 1


if __name__ == "__main__":
    raise SystemExit(main())
