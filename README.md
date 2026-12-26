# FinBase Support Assistant (RAG)

## Setup
    pip install -r requirements.txt
    streamlit run app.py
    $env:GEMINI_API_KEY="your-new-key"
    $env:GEMINI_MODEL="gemini-flash-lite-latest"
    python evaluate.py

## Environment variables (optional)
- `GEMINI_API_KEY`: enables LLM answers. Without it the app quotes the best retrieved passage.
- `GEMINI_MODEL`: default `gemini-flash-latest`.

## Architecture
PDFs -> pypdf -> cleaning -> section/FAQ chunking -> bge-small embeddings -> FAISS
Query -> follow-up rewrite -> BM25 + dense -> reciprocal rank fusion -> coverage check -> Gemini -> answer + citations

## Choices and trade-offs
- Chunks follow sections and FAQ items (900 characters, 2-line overlap), so citations name a real section and page.
- Repeated FAQs, templated filler and ID metadata are removed so they do not crowd the top results.
- Hybrid search: BM25 catches codes such as U69 and T+2, embeddings catch paraphrases.
- bge-small is small and runs on CPU. If it cannot load, TF-IDF is used and the app header says so.
- Flat FAISS index: exact search is enough for a corpus this small.
- Hallucination control: abstain on low word coverage, context-only prompt, temperature 0, visible sources.

## Evaluation
    python evaluate.py --judge
30 questions (22 answerable, 8 that must be refused). Metrics: hit@5, MRR, precision@5, recall@5, correctness,
citation precision, numeric groundedness, abstention and (with `--judge`) LLM-judged faithfulness.
A chunk counts as relevant if it is from the expected file and contains the expected text, so these are approximate.
Set `EVAL_DELAY` (seconds) if the API returns rate limit errors.

## Known limits
- The coverage check is lexical, so some near-topic questions get through; Gemini is then the second guard.
- Answers without valid citations are rejected, but a valid citation number does not prove the claim.
- Source conflict: payments Section 2 pays delay compensation after T+2, while the Section 21 matrix gives
  T+5 for some transaction types.
- PDF tables are read as plain text.

## Deploy (Streamlit Community Cloud)
Push this folder to GitHub, create an app at share.streamlit.io with `app.py` as the entry file,
and add `GEMINI_API_KEY` under Secrets.