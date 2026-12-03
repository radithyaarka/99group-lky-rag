---
title: Ask Lee Kuan Yew
emoji: 🇸🇬
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: A RAG chatbot over Lee Kuan Yew's archived speeches
---

# Ask Lee Kuan Yew

A retrieval-augmented chatbot over 43 transcripts of Lee Kuan Yew's speeches and press
conferences, held by the National Archives of Singapore, 1959–1995.

Ask a question and he answers in his own voice, in the first person, from what he
actually said in public. Every claim is tied to the transcript it came from, and where
the archive is silent he says so instead of guessing.

The full source, the evaluation and the engineering notes are in the GitHub repository:
**https://github.com/radithyaarka/99group-lky-rag**

## How it answers

1. **Retrieval.** BM25 over 459 chunks of about 170 words each, with a curated synonym
   table so a modern question reaches period vocabulary, and question-noise stripping
   because every question contains his name.
2. **Gates.** A year outside 1959–1995 is declined. A question containing a word no
   transcript ever uses is declined. Coverage of the question's IDF-weighted terms must
   reach 35%. If a gate refuses, the model is never called: a model asked about a topic
   the archive does not cover will answer from its own memory of him.
3. **Generation.** A model reads the retrieved passages in full and answers in his voice,
   citing `[1] [2]`.
4. **Check.** The reply's content words are weighted by IDF and measured against the
   passages. Below 0.62 it is discarded and his own quoted sentences are served instead.

## Configuration

The app runs without any key and answers with his own quoted sentences. To let a model
answer in his voice, set these Space secrets:

| Secret | Value |
| --- | --- |
| `LKYRAG_LLM_API_KEY` | an API key (a free Gemini key works) |
| `LKYRAG_LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `LKYRAG_LLM_MODEL` | `gemini-3.5-flash-lite` |

Any OpenAI-compatible endpoint works.

## The corpus

43 transcripts, 69,928 words, downloaded as PDFs from
`https://www.nas.gov.sg/archivesonline/data/pdfdoc/{id}.pdf` and parsed, cleaned and
chunked by the scripts in this repository. Nothing is copied from another project's
corpus. The corpus is committed, so the image builds and runs with no network access.

## What is measured

| Retrieval (18 answerable questions) | Value |
| --- | --- |
| recall@5 | 1.000 |
| recall@1 | 0.667 |
| MRR | 0.784 |

| Generated mode | Value |
| --- | --- |
| Answerable answered | 16–17/18 |
| Paraphrase answered | 7/8 |
| Unanswerable declined | 7/7 |
| Personal questions wrongly answered | 0/6 |

The last row is the honest limit: the corpus is speeches, not memoirs, so questions
about the man rather than his politics are declined rather than answered from invention.
The retrieval-only mode gets all six of those wrong, which is the clearest measure of
what the model adds.

## Limits

- 43 transcripts are not his complete record, and absence of evidence here is not
  evidence of absence.
- BM25 misses deep paraphrase; one of eight paraphrase questions is refused for that
  reason.
- The generated mode is non-deterministic, so those numbers are one run and could differ
  by a question or two.
