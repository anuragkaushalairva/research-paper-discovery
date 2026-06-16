"""Central configuration. Reads .env automatically."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# ── Provider: "ollama" (local, free) or "openai" ──────────────────────────
PROVIDER = os.getenv("PROVIDER", "ollama").lower()

# OpenAI (used only when PROVIDER=openai)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Ollama (used only when PROVIDER=ollama)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.1:8b")  # answers + RAGAS judge

# ── arXiv fetch ───────────────────────────────────────────────────────────
ARXIV_QUERY = "reinforcement learning"
NUM_PAPERS = 5
# Download + parse full PDFs (True) or chunk abstracts only (False).
# Full text is what makes 512-token chunking meaningful; abstracts are < 1 chunk.
USE_FULL_TEXT = True

# ── Chunking: 512 tokens, 50% overlap ─────────────────────────────────────
CHUNK_SIZE = 512
CHUNK_OVERLAP = 256  # 50% of CHUNK_SIZE

# ── Vector store ──────────────────────────────────────────────────────────
CHROMA_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "arxiv_papers"
PDF_DIR = BASE_DIR / "data" / "pdfs"
# Cached chunked docs (with the topic) so query.py can rebuild the hybrid
# retriever and reuse an existing index without re-downloading/re-embedding.
DOCS_CACHE = BASE_DIR / "data" / "indexed_docs.json"
# Embed in batches — a single huge embed call can crash the local Ollama runner.
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))

# ── Hybrid retrieval ──────────────────────────────────────────────────────
RETRIEVER_K = 4         # docs returned per sub-retriever
BM25_WEIGHT = 0.5       # keyword
SEMANTIC_WEIGHT = 0.5   # embedding

# ── RAGAS (tuned for a slow local judge) ──────────────────────────────────
RAGAS_MAX_CONTEXTS = 4   # contexts graded per query (precision = 1 LLM call each)
RAGAS_MAX_WORKERS = 2    # keep low: one Ollama instance can't serve a big fan-out
RAGAS_TIMEOUT = 600      # seconds per job; local 8B models are slow
