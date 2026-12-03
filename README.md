# What would Lee Kuan Yew do?

A RAG chatbot over transcripts of Lee Kuan Yew's speeches and press conferences, built for
the 99 Group AI Aptitude Challenge (Section 3). Ask a question across life, geopolitics or
history and he answers in his own voice. Every claim is tied to the National Archives of
Singapore record it came from, and when the archive says nothing, he says so instead of
guessing.

![A question, an answer, and the archive source behind it](./docs/01-answer.png)

```
cd section3-lky-rag
$env:PYTHONPATH = "src"
python -m pytest -q                      # 64 tests, no network
python -m uvicorn lkyrag.api:app --port 8100
# open http://127.0.0.1:8100

python -m lkyrag.cli "What did you think of the press?"   # terminal, multi-turn
```

No API key is needed: the app answers with his own sentences. With one, a model answers
in his voice from the same retrieved passages.

## Contents

- [What it looks like](#what-it-looks-like)
- [How the RAG works](#how-the-rag-works)
- [What it does](#what-it-does)
- [Measured, not asserted](#measured-not-asserted)
- [Architecture](#architecture)
- [Things that went wrong (and what fixed them)](#things-that-went-wrong-and-what-fixed-them)
- [Deploying](#deploying)
- [Limitations](#limitations)

## What it looks like

Six screens from one sitting, in the order they happened.

**An answer.** His words, in the first person, with the grounding verdict, the confidence, the
model that answered, and the archive passage behind it.

![An answer to a policy question](./docs/01-answer.png)

**A conversation.** The thread keeps going: a second question follows the first, and each
answer sits under the question it belongs to. Follow-up prompts appear under every reply.

![Two questions and two answers in one thread](./docs/02-conversation.png)

**A follow-up answered, then a question outside the corpus.** "Is singapore a small country?"
is answered about Singapore; "what is pizza?" immediately afterwards is refused rather than
answered from the model's own knowledge, and the prompts switch to a different set because the
answer was declined.

![A follow-up answered, then a question outside the corpus](./docs/03-followups.png)

**Two refusals, one of them a limitation.** "what is pizza?" is correctly outside the corpus.
"what di you thiinl about malaysia" should have been answered — Malaysia is in the archive —
but the typos read as unknown words. That is a documented limit, not a feature. See
[Limitations](#limitations).

![A question refused correctly, then a typo refused incorrectly](./docs/04-declined.png)

**An answer and a refusal side by side.** The Indonesia answer cites five passages; the
mistyped Malaysia question below it is refused for the reason above.

![An answer with five sources, then a refused typo](./docs/05-limits.png)

**While it reads.** The reply arrives behind a typing indicator, and the composer stays put.

![The typing indicator while an answer is being composed](./docs/06-thinking.png)

## How the RAG works

The order is what makes this retrieval-augmented rather than a chatbot with a search box
bolted on:

```
question
   │
   ▼
BM25 over 459 chunks ──────────────► top passages
   │                                      │
   ▼                                      ▼
gates: out-of-range year?          sentence-level quotes,
 unseen vocabulary?                 one per record
 coverage of IDF terms?
   │
   ├── refused ──► "I did not address this" (no model call: it would answer from memory)
   │
   ▼
model reads the passages, in his voice, citing [1] [2]
   │
   ▼
grounded_share >= 0.62 ? ── no ──► fall back to his own words
   │ yes
   ▼
answer + the passages it drew on
```

Three decisions carry most of the weight:

- **The model is never asked a question the archive cannot answer.** The gates run first.
  A model given a topical-but-useless passage invents an answer; a model given nothing at
  all invents one faster. So the refusal happens before generation.
- **The model reads whole chunks, not the two-sentence quotes.** The quote is a display
  format chosen for the reader. A model shown only 40 words abstains on questions the full
  passage answers: measured at 0 of 8, then 8 of 8 on the answerable set while this was
  being built.
- **Its reply is measured, not trusted.** `grounded_share` weights every content word by
  IDF and compares it with the passages; a reply below 0.62 is discarded and the
  extractive answer is served instead. A sentence-level model can be argued with; a number
  can be calibrated.

The prompt asks for the first person, because the brief asks for a chatbot that responds
as Lee Kuan Yew. It also forbids every claim the passages do not contain, and the check
above enforces that rather than hoping.

## What it does

- **A chat window, not a document.** One screen: the conversation scrolls, the composer
  stays at the bottom, Enter sends. Answers arrive as messages with the question above
  them, so it is always obvious which reply belongs to which question. Each answer
  carries follow-up prompts, rotated so the same three do not sit under every reply.
- **43 transcripts, 1959–1995, 69,928 words.** Downloaded directly from the National
  Archives of Singapore as PDFs, parsed, cleaned and chunked by this repo. Nothing is
  copied from another project's corpus.
- **Answers in his voice, from his record.** Two to five sentences in the first person,
  with the passages behind them shown as verbatim quotations behind a "sources" toggle.
- **Declines when it should.** A year outside 1959–1995, a word no transcript uses, or a
  model that judges the passages off-topic. All three are measured.
- **Follow-up questions.** Earlier turns resolve what "that" refers to; they are never a
  source of facts.

## Measured, not asserted

Two reports, because the two halves fail differently.

`eval/results.md` (`python scripts/run_eval.py`) is retrieval-only, so it runs offline and
costs nothing. It scores 18 answerable questions, 8 paraphrase questions, 7 the corpus
cannot answer, and 6 about the man himself.

| Retrieval (answerable set) | Value |
| --- | --- |
| recall@5 | 1.000 |
| recall@3 | 0.889 |
| recall@1 | 0.667 |
| MRR | 0.784 |

| Grounding (extractive) | Value |
| --- | --- |
| Unanswerable declined | 6/7 |
| False answers | 1 |
| Paraphrase answered | 7/8 |
| Personal questions wrongly answered | 6/6 |

`eval/results-generated.md` (`python scripts/run_eval_generated.py`) scores what a reader
actually sees with a key configured. It costs one model call per question, so it is not in
the test suite.

| Generated mode | Value |
| --- | --- |
| Answerable answered | 16–17/18 across runs |
| Paraphrase answered | 7/8 |
| Unanswerable declined | 7/7 |
| Personal questions wrongly answered | 0/6 |
| Answers that broke character | 0 |

The personal row is the clearest measure of what the model adds. "What did your mother
mean to you?" is answered by the extractive mode with "I do not mean extra benefits or
wages" — the words overlap and the meaning does not. The generated mode declines it,
because judging whether evidence answers a question is not a lexical operation.

The one remaining extractive false answer is "climate change adaptation", which survives
the vocabulary gate because the corpus contains "adaptations" in an unrelated sentence.
Fixing it needs real entailment, not a better threshold, so it is documented rather than
papered over.

## Architecture

```
NAS PDFs ──► fetch_corpus.py ──► corpus/raw.jsonl
                                        │
                                        ▼
                                 build_corpus.py
                                        │
                          ┌─────────────┴─────────────┐
                          ▼                           ▼
                 corpus/speeches.jsonl       corpus/chunks.jsonl
                     (metadata)                  (459 passages)
                                                        │
                                                        ▼
                                              retrieval.py  (BM25 + synonyms)
                                                        │
                                                        ▼
                                              answer.py     (gates, sentence
                                                             selection, citation)
                                                        │
                                        ┌───────────────┴───────────────┐
                                        ▼                               ▼
                                   service.py ──► llm.py          cli.py
                                        │        (his voice,
                                        ▼         checked)
                                   FastAPI + Jinja
```

The pipeline is split into fetch and build so the corpus can be rebuilt offline.
`scripts/fetch_corpus.py` is the only file that needs the network; the generated JSONL is
committed.

### Retrieval: BM25, deliberately

The corpus is 70k words, so an exact lexical index fits in memory, rebuilds in under a
second and needs no model download, GPU or API key. Questions about his positions tend to
use the words he used, which is exactly what BM25 rewards.

Two additions close its known gaps:

- **A curated synonym table** with weight 0.35, so a modern question ("meritocracy",
  "healthcare") reaches period vocabulary without letting a synonym outrank a passage that
  uses the question's own words.
- **Question-noise stripping**: every question names Lee Kuan Yew, so his name and the
  verbs of asking are removed before scoring. Left in, they match most chunks and flatten
  the ranking.

The paraphrase set exists to keep this honest: 7 of 8 answered is what a lexical index does
when the question shares no vocabulary with the speech, and it is reported next to the
1.000 rather than behind it.

### Chunking

Chunks are packed from whole sentences to about 170 words with one sentence of overlap.
Speeches are rhetorical: the evidence for a claim usually sits in the sentence after it,
so a hard cut on word count silently separates them. The letterhead is stripped before
indexing because "speech by the prime minister" appears in all 43 documents and would
dominate every match. A paragraph break in the middle of a sentence is rejoined, or a
quote begins mid-thought.

### Abstention

The most useful finding in this project: the questions the corpus cannot answer are
distinguishable by vocabulary alone. Every unanswerable question in the eval set contains
at least one word that appears nowhere in 70k words of general English; the answerable
ones contain none. Checking a six-letter prefix catches inflections ("restructure" vs
"restructuring") without a stemmer.

The vocabulary gate cannot tell a *confident wrong answer* from a right one, though, and
neither can any threshold: "What did you study at university?" was answered with "A
professor from the University of London was invited to study the matter". That failure is
what the model is for. It is also why the model is measured against the passages rather
than believed.

## Things that went wrong (and what fixed them)

1. **`pypdf` returns a broken byte for apostrophes.** Every possessive split into a
   garbage token. Fixed by normalising U+FFFD and the smart quotes before tokenizing.
2. **The letterhead leaked into the index.** All 43 documents open with a shouted header
   containing "speech by the prime minister", so that phrase matched everything. Fixed by
   splitting the letterhead on the date that closes it and indexing only the body.
3. **Title extraction was a chain of phrase deletions.** Cutting phrases out of the middle
   of a clause left orphans ("Opening of", "French Festival At"). Fixed by modelling the
   letterhead as a grammar — `[DOCTYPE] [SPEAKER] [AT] <occasion> [ON <date>]` — and
   deleting whole clauses, plus a small override table for the four records that defeat
   the rule.
4. **`[This para was not read]` was quoted as his own words.** Stenographer's notes are
   inside the text. Fixed by stripping bracketed editorial annotations.
5. **Synonym expansion outranked the question's own terms.** "Meritocracy" returned a
   letter about English teachers. Fixed by weighting synonyms at 0.35.
6. **Every question contains "Lee Kuan Yew".** Those tokens matched most chunks. Fixed by
   stripping query noise.
7. **Chunk-level ranking admitted off-topic quotes.** "When did Singapore gain
   independence?" quoted a paragraph about identity cards, because the chunk scored well
   on scattered terms. Fixed by ranking at the sentence level and requiring sentence
   overlap with the question.
8. **One common word was enough to count as grounded.** "Ride-hailing companies" matched
   any sentence containing "companies", so the bot answered 6 of 7 unanswerable questions.
   Fixed by weighting each question term by IDF.
9. **The second quote was a non sequitur.** Adjacent chunks overlap by a sentence, so the
   "supporting" quote repeated the first. Fixed by requiring 40% novel content and a
   different speech.
10. **`httpx.ASGITransport` is async-only in 0.28.** The suite went from 30 passing tests
    to 8 errors on a dependency upgrade. Fixed by running each API test through
    `asyncio.run` rather than adding pytest-asyncio for eight tests.
11. **`TRAILING_TIME` ate the word "at".** The regex `(?:AT\s+)?\d{1,2}[.:]\d{2}` matched
    inside "FESTIVAL AT MANDARIN HOTEL", silently truncating long titles. Fixed with a
    word boundary and an explicit `AT <time>` anchor.
12. **A trailing regex only matched uppercase text.** `rpartition(" and ")` found nothing
    because the letterhead was still in capitals at that point in the pipeline. Fixed by
    searching case-insensitively.
13. **Tables were quoted as his own words.** Several transcripts embed statistical tables,
    and PDF extraction emits one cell per line, so a "sentence" could be a column of
    percentages: asking about the Speak Mandarin Campaign returned Table IV and no
    statement at all. Fixed by deleting each block from its `Table N` caption to the source
    line that closes it. A caption with no closing marker is left alone rather than guessed
    at, because deleting prose is the worse error.
14. **The time and venue leaked into the first chunk.** Some letterheads put "AT 6.30 PM"
    and the shouted title *below* the date, so the split on the date kept them in the body
    and a quote began "AT 3.00 PM If, ten years ago...". Fixed by dropping those lines from
    the start of the body. The `\b` anchor in the clock pattern never matched "A.M."
    because a word boundary needs a word character after it; a `(?![A-Za-z])` lookahead
    does.
15. **Interviewer questions were quoted as his answers.** A press conference transcript
    alternates "Question : ..." and "Prime Minister : ...", and both were indexed, so
    "Question : Could I start the ball rolling about China and Africa?" was attributed to
    him. Fixed by cutting each question turn up to the next speaker label, and by removing
    the labels themselves so a quote does not begin "PM :".
16. **The model abstained on 8 of 8 answerable questions.** It was being handed the
    two-sentence quotes instead of the passages. A 40-word excerpt is thin evidence for
    "does this speech answer the question?", so the honest answer was always no. Fixed by
    giving it the whole retrieved chunks. Same questions, same prompt: 8 of 8 after.
17. **The model cited one passage and paraphrased three.** Asked to mark its sources, a
    small model names the one it leaned on hardest and silently reuses the rest, so a
    reader could verify one claim in four. Fixed by scoring every passage against the
    answer's vocabulary and showing the ones it actually borrowed from.
18. **A refusal described the retrieval machinery.** "The provided text only mentions a
    mother in another context" is not something a person says. Fixed by cutting sentences
    that talk about the passages, and keeping "I did not address this in these speeches",
    which is.
19. **Scanner damage was quoted as his words.** The archive's own OCR left "wlll" and
    "willl" for *will*, and "administrative digits" for *administrative abilities*, which
    reached a generated answer and made a sentence about a disciplined workforce read as
    nonsense. Found by looking for word shapes English cannot produce — no vowel, a triple
    letter, a doubled final consonant — rather than by reading 70k words. The acronyms that
    only look impossible (CCCs, GATT, MNCs, FSBC, LBKM, SMPH) are left alone, and a test
    holds that line.
20. **Five passages made the model stitch unrelated quotations together.** Asked why
    Singapore is a good country, it joined a line about teachers to a line about officers'
    loyalty, and the result read as one argument. Retrieval now returns eight, so it has
    enough material to answer from rather than enough to improvise with.
21. **Follow-up prompts were answered as if they were new questions.** "Give me an example"
    was searched on its own, so "example" matched a speech about Singapore's separation and
    the bot replied as though that were the subject. A follow-up now inherits the subject of
    the nearest earlier question that has one — nearest, because the turn before may itself
    be a follow-up — and only its subject words, because copying the earlier question whole
    made "what did it cost" inherit "example" and answer with the cost of a building.
22. **A prompt that reliably produces a refusal is worse than no prompt.** The first set of
    follow-ups included "who disagreed with you" and "what did it cost", which the archive
    cannot answer, so the nicest-looking buttons in the interface mostly returned "I did not
    address this". They now ask about the previous subject, and the refused path gets its
    own set.

## Layout

```
section3-lky-rag/
├── corpus/            speeches.jsonl (metadata), chunks.jsonl (retrieval units), raw.jsonl
├── eval/              questions.jsonl (39 labelled), results.md, results-generated.md
├── scripts/           fetch_corpus.py, build_corpus.py, build_eval_set.py, run_eval.py,
│                      run_eval_generated.py, deploy_space.py
├── src/lkyrag/        retrieval.py, answer.py, service.py, llm.py, api.py, cli.py, models.py
├── static/            styles.css
├── templates/         index.html
└── tests/             64 tests
```

## Deploying

The app is a plain ASGI service, so any container host runs it. Everything needed is in
this repo:

```
Dockerfile                builds python:3.12-slim, installs the package, serves on 7860
README-HF.md              becomes the README.md of a Hugging Face Space, because the
                          frontmatter declaring sdk: docker has to live there and this
                          README must not have it
scripts/deploy_space.py   creates the Space and uploads every file over the HTTP API
```

The image is verified locally:

```
docker build -t lkyrag .
docker run --rm -p 7861:7860 lkyrag
curl http://127.0.0.1:7861/api/health
# {"status":"ok","documents":43,"chunks":459,"words":69928,...}
curl -X POST http://127.0.0.1:7861/api/ask -H "Content-Type: application/json" \
     -d '{"question":"What did you think of the press?"}'
```

It returns grounded answers with no network access and no API key, because the corpus is
committed and the retrieval layer is pure Python. The container is about 200 MB and needs
no model download at runtime.

### Why there is no public URL

Deployment was attempted, and the results are worth recording rather than leaving as a
gap:

| Host | Result |
| --- | --- |
| Hugging Face Spaces (Docker, public) | **402** — "hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription". Verified directly against the API, with `private: false` and with `hardware: cpu-basic`; static Spaces still work, compute Spaces do not. |
| Hugging Face Spaces (Gradio) | **402**, same reason. ZeroGPU is closed to this account too. |
| Render free tier | Sign-up requires a payment card when connecting GitHub. |

So the app runs locally and in a container, and hosting is the only step left. To put it
online:

```
$env:HF_TOKEN = "<write token>"     # needs a PRO account for a Docker Space
python scripts/deploy_space.py
```

or point any container host at the repository: there is no build step beyond
`docker build`, no database, and no external service except the optional model call.

## Configuration (optional)

The extractive mode needs nothing. To let a model answer in his voice:

```
LKYRAG_LLM_API_KEY=<key>
LKYRAG_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LKYRAG_LLM_MODEL=gemini-3.5-flash-lite
```

A free key is available at https://aistudio.google.com/apikey. `.env` is gitignored;
`.env.example` documents the variables. Any OpenAI-compatible endpoint works. Without a
key, `mode: "generated"` returns the extractive answer with a note explaining the fallback,
and the tests run against a stand-in so the suite never touches the network.

## Limitations

- **The corpus is 43 transcripts, not his complete record, and they are speeches, not
  memoirs.** Questions about the man rather than his politics ("what did your mother mean
  to you?") are answered 6 out of 6 wrongly by the extractive mode and declined 6 out of 6
  by the generated one. The right fix is more of his own words, not a looser threshold.
- **Extractive answers read as quotations, not as analysis.** They are the most defensible
  form for a historical archive, but they do not synthesise across speeches the way the
  model does.
- **One extractive false answer remains** ("climate change adaptation"), documented above.
- **BM25 will miss deep paraphrase.** One of eight paraphrase questions is refused for that
  reason. Embeddings would help; `eval/results.md` is what would justify the cost.
- **The generated mode is non-deterministic.** The numbers in `results-generated.md` are
  one run; a different sample could differ by a question or two.
- **A typo in a question is read as a subject the archive never covers.** The vocabulary
  gate treats a word absent from the corpus as a new topic, which is what makes the bot
  decline "cryptocurrency" instead of guessing — but it also means "what di you thiinl
  about malaysia" is refused, because `di` and `thiinl` are not words in 1959–1995. The
  words are the user's, not the archive's, and one of them (`thiinl`) is two edits from
  `think`. A nearest-word check for short tokens would fix it; it was left out because each
  attempt either let real unknown words through (`pizza`) or still rejected `thiinl`, and a
  half-tuned heuristic is worse than a documented limit. Quoting the refusal back
  ("the words `di`, `thiinl` do not appear") at least tells the reader what happened.
- **No public URL.** See [Deploying](#deploying); the hosts that are free for a private
  individual either now require payment or require a card to sign up.

## Sources

Every record is a PDF published by the National Archives of Singapore at
`https://www.nas.gov.sg/archivesonline/data/pdfdoc/{id}.pdf`. The id, title, date and
source URL for each transcript are in `corpus/speeches.jsonl`, and each is linked from the
UI.
