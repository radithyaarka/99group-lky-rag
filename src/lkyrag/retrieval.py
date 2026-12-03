"""Retrieval over the speech corpus.

BM25 is the right tool here rather than an embedding model:

  * the corpus is 73k words, so an exact lexical index fits in memory and is
    rebuildable in well under a second,
  * questions about Lee Kuan Yew's positions are usually phrased with the words
    he used ("meritocracy", "bilingualism", "gum", "Housing Board"), and BM25
    rewards that exact overlap,
  * it needs no model download, no GPU and no key, so the demo runs offline.

The lexical gap that BM25 does miss ("cost of living" vs "inflation") is closed
by a small curated synonym table, not by a bigger model.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "corpus"

TOKEN_RE = re.compile(r"[a-z][a-z0-9']*|\d{4}")

STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of in on at to for from by with
    as is are was were be been being am do does did doing have has had having i me my we our
    you your he him his she her it its they them their what which who whom whose when where
    why how not no nor so such both either neither each every all any some few more most
    other another same own just also very too only can will would shall should could may
    might must about into over under again further once here there out up down off above
    below between during before after while because though although since until upon
    """.split()
)

# Words a question uses that a 1960s-1990s speech would not. Each maps to the
# vocabulary the corpus actually contains, so a modern question still retrieves.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "meritocracy": ("merit", "ability", "talent", "scholarship"),
    "inequality": ("income", "rich", "poor", "gap", "wages"),
    "housing": ("flat", "hdb", "home", "estate", "housing"),
    "public": ("government", "state"),
    "healthcare": ("health", "hospital", "medical", "medicine"),
    "education": ("school", "university", "teachers", "students", "education"),
    "immigration": ("immigrant", "foreign", "talent", "population"),
    "population": ("birth", "babies", "family", "immigration"),
    "corruption": ("corrupt", "integrity", "honest"),
    "defence": ("defense", "army", "saf", "military", "security"),
    "language": ("english", "mandarin", "malay", "tamil", "bilingual"),
    "bilingualism": ("bilingual", "english", "mandarin", "mother", "tongue"),
    "economy": ("economic", "growth", "investment", "trade", "industry"),
    "welfare": ("subsidy", "help", "assistance", "relief"),
    "democracy": ("vote", "election", "opposition", "parliament"),
    "press": ("newspaper", "media", "journalist", "editor"),
    "religion": ("religious", "islam", "muslim", "church", "faith"),
    "succession": ("leadership", "successor", "retire"),
    "gum": ("gum", "chewing"),
    "water": ("water", "malaysia", "supply"),
    "china": ("china", "chinese", "beijing"),
    "west": ("america", "britain", "europe", "western"),
    "trade": ("trade", "union", "workers"),
    "workers": ("worker", "labour", "labor", "union", "wages"),
    "tax": ("tax", "levy", "revenue"),
    "crisis": ("crisis", "recession", "depression", "unemployment"),
    "independence": ("independence", "separation", "merger", "malaysia"),
}


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower().replace("’", "'"))
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


# A curated synonym should pull its passage into the candidate set, never let it
# outrank a passage that uses the question's own words.
SYNONYM_WEIGHT = 0.35

# Every question in this app is about Lee Kuan Yew, so his name and the verbs of
# asking carry no signal. Left in, they match most chunks and flatten the ranking.
# Generic task verbs ("plan", "handle") belong here too: they say what kind of
# answer is wanted, not what it is about.
QUERY_NOISE = frozenset(
    """
    lee kuan yew minister prime mr mrs senior
    say said says saying tell told think thought believe believed view views opinion
    mention mentioned discuss discussed talk talked speak spoke speaking remark remarked
    argue argued suggest suggested explain explained describe described according
    exactly actually really please
    plan plans planned planning handle handling deal approach
    """.split()
)


def query_terms(text: str) -> list[str]:
    """Tokens that carry the question's actual subject."""
    return [token for token in tokenize(text) if token not in QUERY_NOISE]


def expand(tokens: list[str]) -> list[tuple[str, float]]:
    """Return query terms with a weight. The question's own words weigh more.

    Synonym expansion closes the vocabulary gap between a modern question and a
    1960s speech, but it also pulls in passages that merely share the broader
    theme. Weighting is what keeps "meritocracy" from returning a letter about
    English teachers just because both mention ability and talent.
    """
    out: list[tuple[str, float]] = []
    seen: dict[str, float] = {}
    for token in tokens:
        if token not in seen or seen[token] < 1.0:
            seen[token] = 1.0
            out.append((token, 1.0))
        for synonym in SYNONYMS.get(token, ()):
            if synonym not in seen:
                seen[synonym] = SYNONYM_WEIGHT
                out.append((synonym, SYNONYM_WEIGHT))
    return out


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    doc_id: str
    title: str
    date: str
    kind: str
    source_url: str
    text: str
    score: float

    def citation(self) -> dict[str, str]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "date": self.date,
            "kind": self.kind,
            "source_url": self.source_url,
        }


@dataclass(frozen=True)
class Document:
    id: str
    kind: str
    title: str
    date: str
    source_url: str
    word_count: int
    chunk_count: int


def load_documents(path: Path | None = None) -> list[Document]:
    target = path or CORPUS_DIR / "speeches.jsonl"
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [
        Document(
            id=row["id"],
            kind=row["kind"],
            title=row["title"],
            date=row["date"],
            source_url=row["source_url"],
            word_count=row["word_count"],
            chunk_count=row["chunk_count"],
        )
        for row in rows
    ]


class Retriever:
    """BM25 over chunks, with the document title folded into each chunk's terms."""

    K1 = 1.5
    B = 0.75

    def __init__(self, chunks: list[dict], documents: list[Document]) -> None:
        self.documents = {doc.id: doc for doc in documents}
        self.chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        self.texts = [chunk["text"] for chunk in chunks]
        self.doc_id_of = [chunk["doc_id"] for chunk in chunks]
        self._terms = [self._index_terms(chunk) for chunk in chunks]
        self._lengths = [len(terms) for terms in self._terms]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._df: Counter[str] = Counter()
        for terms in self._terms:
            self._df.update(set(terms))
        self._n = len(self._terms)
        self._tf = [Counter(terms) for terms in self._terms]
        # Terms grouped by their first six letters, so an unseen word can be
        # checked against its inflected forms cheaply.
        self._prefixes: dict[str, set[str]] = {}
        for term in self._df:
            if len(term) >= 6:
                self._prefixes.setdefault(term[:6], set()).add(term)

    def _index_terms(self, chunk: dict) -> list[str]:
        """Index the chunk with its document's title so a title match can rank a chunk.

        A chunk that never says "Speak Mandarin Campaign" but belongs to that
        speech should still surface for that query.
        """
        doc = self.documents.get(chunk["doc_id"])
        title = doc.title if doc else ""
        return tokenize(f"{title} {chunk['text']}")

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def idf(self, term: str) -> float:
        """Inverse document frequency, exposed so callers can weigh question terms."""
        return self._idf(term)

    def max_idf(self) -> float:
        """The IDF a term would get if it appeared in no document at all.

        Used to score a question's out-of-vocabulary terms: a word the corpus
        never uses is maximally distinctive, which is exactly the signal that the
        question is outside the corpus's scope.
        """
        return math.log(1 + (self._n + 0.5) / 0.5) if self._n else 1.0

    def is_unseen(self, term: str) -> bool:
        """True only if no document uses this word or a morphological variant of it.

        A plain `df == 0` check is too aggressive: "restructure" is absent while
        "restructuring" is present, and "vehicle" may appear where "vehicles" does
        not. Comparing a long shared prefix catches those inflections without a
        stemmer dependency, while still rejecting genuinely new words like
        "cryptocurrency" or "covid".
        """
        if self._df.get(term, 0) > 0:
            return False
        if len(term) < 6:
            return True
        stem = term[:6]
        return not any(vocabulary_term.startswith(stem) for vocabulary_term in self._prefixes.get(stem, ()))

    def search(self, query: str, limit: int = 6) -> list[Passage]:
        if not self._n:
            return []
        weighted_terms = expand(query_terms(query))
        if not weighted_terms:
            return []

        scores: list[float] = []
        for index in range(self._n):
            tf = self._tf[index]
            length = self._lengths[index] or 1
            score = 0.0
            for term, weight in weighted_terms:
                frequency = tf.get(term)
                if not frequency:
                    continue
                denominator = frequency + self.K1 * (1 - self.B + self.B * length / (self._avg_length or 1))
                score += weight * self._idf(term) * frequency * (self.K1 + 1) / denominator
            scores.append(score)

        # Rank exact contiguous phrase matches above scattered term overlap: a
        # question about "the graduate mother scheme" wants the passage that uses
        # that phrase, not one that mentions graduates, mothers and schemes.
        phrase = " ".join(query.split()).lower()
        if len(phrase.split()) >= 3:
            for index, text in enumerate(self.texts):
                if phrase in text.lower():
                    scores[index] += 6.0

        order = sorted(range(self._n), key=lambda i: (-scores[i], self.chunk_ids[i]))
        results: list[Passage] = []
        seen_chunks: set[str] = set()
        for index in order[: limit * 3]:
            if scores[index] <= 0:
                break
            chunk_id = self.chunk_ids[index]
            # The corpus has one entry per chunk, but a duplicated line in a JSONL
            # file would otherwise appear twice and silently halve the passages the
            # model gets to read.
            if chunk_id in seen_chunks:
                continue
            seen_chunks.add(chunk_id)
            doc = self.documents.get(self.doc_id_of[index])
            if doc is None:
                continue
            results.append(
                Passage(
                    chunk_id=chunk_id,
                    doc_id=doc.id,
                    title=doc.title,
                    date=doc.date,
                    kind=doc.kind,
                    source_url=doc.source_url,
                    text=self.texts[index],
                    score=round(scores[index], 4),
                )
            )
        return self._diversify(results, limit)

    @staticmethod
    def _diversify(passages: list[Passage], limit: int) -> list[Passage]:
        """At most two chunks per speech, so one long transcript cannot fill the context."""
        per_doc: Counter[str] = Counter()
        kept: list[Passage] = []
        for passage in passages:
            if per_doc[passage.doc_id] >= 2:
                continue
            per_doc[passage.doc_id] += 1
            kept.append(passage)
            if len(kept) >= limit:
                break
        return kept


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    documents = load_documents()
    chunks = [
        json.loads(line)
        for line in (CORPUS_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return Retriever(chunks, documents)
