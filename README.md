# Research Paper Discovery Engine

A runnable RAG pipeline over arXiv papers with **hybrid search** and **RAGAS** evaluation.
Runs **fully local and free on Ollama** by default; OpenAI is a one-flag switch.

```
arXiv API  ->  chunk (512 tok / 50% overlap)  ->  embed (nomic-embed-text)
           ->  Chroma  ->  BM25 + semantic hybrid retrieval  ->  RAG answer  ->  RAGAS
```

## What `main.py` does

1. Fetches **5 papers** on *"reinforcement learning"* from arXiv (full PDF text, with abstract fallback).
2. Chunks them into **512-token** chunks with **50% (256-token) overlap**.
3. Embeds (**`nomic-embed-text`** via Ollama), stores in **Chroma**, builds a **hybrid retriever** (`BM25` + semantic via `EnsembleRetriever`).
4. Answers **3 test queries** from retrieved context (**`llama3.1:8b`**).
5. Scores retrieval with **RAGAS**: `context_precision` and `context_recall`.

## Quick start (Ollama — default, free)

```powershell
# 1. install Python deps
pip install -r requirements.txt

# 2. pull the models (one-time)
ollama pull nomic-embed-text
ollama pull llama3.1:8b

# 3. config (PROVIDER=ollama is already the default)
copy .env.example .env

# 4. run  (ensure `ollama serve` is running)
python main.py
```

**Timing:** ~1 min for fetch/chunk/embed/answers, then RAGAS takes **~3–8 min** on a local 8B
judge (it grades each retrieved context with an LLM call). This is normal for local models.

## Ask your own questions (`query.py`)

`main.py` runs the fixed 3-query demo. To ask freely, pick your own topic, **and
mix in your own papers**:

```powershell
python query.py
```

On launch it offers to **reuse the last index instantly**, or build a new one from:
- an **arXiv topic** (choose how many papers, or `0` to skip arXiv entirely), and/or
- **your own files** — `.pdf`, `.txt`, `.md`, or a folder of them (paths separated by `;`).

Then you're in a question loop:

```
Q: What is meta-reinforcement learning?
A: ... (grounded answer)
   (from 8 chunks in: ['2301.08028v4'])

Q: add            <- add your own paper(s) to the current index (no re-fetch)
Paths to add (file/folder, ';'-separated): C:\papers\my_paper.pdf

Q: topic          <- rebuild from a new topic and/or your own files
Q: exit
```

**Why `add` matters:** when the arXiv search misses and the answer isn't in the
fetched papers, drop in a PDF you know contains it — it's chunked, embedded, and
merged into the same hybrid (BM25 + semantic) index on the fly. Answers are
grounded in retrieved chunks and cite which papers they came from; if a question
isn't covered, the model says so rather than inventing an answer.

## Switching to OpenAI

Set `PROVIDER=openai` and `OPENAI_API_KEY=sk-...` in `.env`. Everything else is identical;
RAGAS runs in well under a minute on the hosted model.

## Layout

| File | Role |
|------|------|
| `config.py` | All knobs: models, chunk size, weights, paths |
| `src/fetch.py` | Step 1 — arXiv fetch + PDF parse (abstract fallback) |
| `src/chunking.py` | Step 2 — token-based splitting |
| `src/vectorstore.py` | Step 3a — embeddings + Chroma |
| `src/hybrid_search.py` | Step 3b — BM25 + semantic ensemble |
| `src/rag.py` | Step 4 — grounded answer generation |
| `src/evaluation.py` | Step 5 — RAGAS metrics |
| `main.py` | Orchestrates all 5 steps |

## Design notes

- **LangChain, not LlamaIndex.** The brief listed both; the working example is built entirely on LangChain because it provides every required piece natively (`EnsembleRetriever` *is* BM25+semantic hybrid). `llama-index` is left commented in `requirements.txt` to avoid dependency churn — uncomment only if you add a parallel LlamaIndex path.
- **Full text vs. abstracts.** `USE_FULL_TEXT=True` downloads + parses PDFs, which is what makes 512-token chunking meaningful (abstracts are < 1 chunk). Any PDF that fails to download/parse falls back to its abstract — the run never stalls.
- **RAGAS needs ground truth.** `context_recall` and reference-based `context_precision` require a reference answer, so each test query ships with a hand-written `ground_truth`. Scores reflect how well the *retrieved* arXiv chunks support those references — expect non-trivial variation, that's the metric working.

## Cost

**Default (Ollama): $0** — everything runs locally. The OpenAI path costs a few cents per run
(embeddings + `gpt-4o-mini` answers/judging). Tune `NUM_PAPERS` and the RAGAS knobs in `config.py`.

## Common issues

| Symptom | Fix |
|---------|-----|
| `cannot reach Ollama at ...` | Start the server: `ollama serve` |
| `required Ollama model(s) not pulled` | `ollama pull nomic-embed-text` and `ollama pull llama3.1:8b` |
| RAGAS scores are `nan` (timeouts) | Local judge too slow under load — lower `RAGAS_MAX_CONTEXTS` / `RAGAS_MAX_WORKERS` or raise `RAGAS_TIMEOUT` in `config.py` |
| Embedding crashes mid-way (`connection refused`) | Ollama runner overloaded — lower `EMBED_BATCH_SIZE` in `config.py` |
| arXiv returns 0 results | Network/firewall — retry; the client already retries 3× |
| All papers show `(abstract)` | PDF parsing failed (often a transient download) — rerun, or set `USE_FULL_TEXT=False` |
