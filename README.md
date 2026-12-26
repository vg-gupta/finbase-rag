# FinBase Support Assistant (RAG)

## Overview and problem
Customer support answers must come from FinBase's own policy documents, show their source, and be refused
when the documents do not contain them.

**Features:** hybrid search, follow-up questions, quoted citations, refusal, evaluation, tests.
**Stack:** Python, Streamlit, pypdf, FastEmbed (BGE-small), TF-IDF fallback, FAISS, BM25, Gemini.
**Live app:** https://finbase-rag-vikramgupta.streamlit.app/

## Architecture
```mermaid
flowchart LR
  P[PDFs] --> C[Clean and chunk] --> E[BGE-small] --> F[(FAISS)]
  C --> B[(BM25)]
  Q[Question] --> W[Follow-up rewrite] --> F & B
  F & B --> R[Rank fusion] --> G{Pre-gate} -->|pass| L[Gemini JSON] --> V{Validate quotes and figures} --> A[Answer and sources]
  G -->|fail| N[Insufficient information]
  L -->|insufficient| N
  V -->|fail| N
```

## Design choices
- **Preprocessing:** pypdf text, rupee sign repair, ID metadata removed, duplicate FAQs and filler dropped,
  unreadable PDFs skipped with a log warning.
- **Chunking:** by section and FAQ item (900 characters, 2-line overlap) so a chunk never mixes sections.
  Each chunk has document, section, page and chunk ID.
- **Embeddings:** bge-small-en-v1.5 is small and runs on CPU. TF-IDF if it cannot load.
- **Vector store:** FAISS IndexFlatIP. Exact search suits a corpus of a few hundred chunks.
- **Retrieval:** BM25 (codes, amounts) and dense (paraphrases), joined by Reciprocal Rank Fusion, which uses
  ranks only, so the two score scales never need weighting. Policy sections get a 5% boost over FAQ copies.
- **Answerability:** (1) a pre-gate on IDF-weighted word coverage, or dense similarity when BGE is loaded,
  skips clearly unrelated questions; (2) in the same Gemini call, the model labels the question answered,
  insufficient or unsupported, so no extra call is needed.
- **LLM and prompt:** Gemini (`GEMINI_MODEL`), temperature 0, JSON output, context only.
- **Hallucination control:** each citation must quote its chunk word for word, and every figure in the answer
  must appear in a cited chunk or the question. Otherwise the answer is rejected.
- **Follow-ups:** rule-based rewrite that keeps the last topic question. No LLM call.
- **Caching:** the index is cached and rebuilt when a PDF changes.

## Evaluation
`python evaluate.py --judge` writes `eval_report.json` (failed examples and error analysis included).
40 questions in `eval_set.json`: 34 answerable, 6 unsupported. A chunk is relevant when file, section (or an
FAQ) and expected text match; gold chunk IDs and pages are listed in the report. Judgments are rule-based and
not human-reviewed. `--judge` adds LLM-judged faithfulness and relevancy.

Measured with bge-small + FAISS and `gemini-flash-lite-latest`:

| Hit@5 | MRR | Precision@5 | Recall@5 | nDCG@5 |
|---|---|---|---|---|
| 0.97 | 0.91 | 0.49 | 0.75 | 0.83 |

| Correctness | Citation precision | Citation recall | Abstention |
|---|---|---|---|
| 0.91 | 0.93 | 0.94 | 1.00 |

Faithfulness 0.97 and relevancy 1.00, judged by the same Gemini model and not human-reviewed.

## Setup
    pip install -r requirements.txt
    streamlit run app.py
    pip install -r requirements-dev.txt && python -m pytest

## Environment variables
See `.env.example` for names. The app does not load `.env` files: set variables in the terminal or in
`.streamlit/secrets.toml` (never commit it). `evaluate.py` reads terminal variables only.

## Deployment
Streamlit Community Cloud, entry file `app.py`, key and model under Secrets.

## Known limitations
- A real quote and matching figures do not prove the claim is interpreted correctly.
- Calculated figures (for example interest on a balance) are rejected.
- Without Gemini, related but unanswered questions can get an unrelated passage.
- PDF tables are read as plain text, so row and column links can be lost.
- Source conflict: payments Section 2 and the Section 21 matrix give different delay-compensation start points.
- Follow-up detection is rule-based and keeps one topic.
- The evaluation set was written alongside the code, so it is not an independent test.

## Future improvements
Table-aware extraction, a reranker, and a human-labelled held-out test set.
