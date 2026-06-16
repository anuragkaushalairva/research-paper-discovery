"""Research Paper Discovery Engine — runnable end-to-end example.

Pipeline:
  1. Fetch 5 arXiv papers on "reinforcement learning"
  2. Chunk them (512 tokens, 50% overlap)
  3. Embed (text-embedding-3-small) -> Chroma; hybrid BM25 + semantic retrieval
  4. Answer 3 test queries from retrieved context
  5. Score retrieval with RAGAS (context_precision, context_recall)

Run:  python main.py
"""
from __future__ import annotations

import logging
import sys

# Windows consoles default to cp1252; force UTF-8 so paper text / unicode in
# answers prints without crashing or showing replacement chars.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import config
from src.chunking import chunk_papers
from src.doc_cache import save_docs
from src.evaluation import run_ragas_evaluation
from src.fetch import fetch_papers
from src.hybrid_search import build_hybrid_retriever
from src.rag import generate_answer, get_llm
from src.vectorstore import build_vectorstore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
# Quiet noisy libraries.
for noisy in ("httpx", "chromadb", "urllib3", "openai", "arxiv"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

logger = logging.getLogger("main")


# 3 test queries, each with a reference answer (ground truth) for RAGAS.
TEST_QUERIES = [
    {
        "question": "What is reinforcement learning?",
        "ground_truth": (
            "Reinforcement learning is a machine learning paradigm in which an "
            "agent learns to make sequential decisions by interacting with an "
            "environment, receiving rewards or penalties, and optimizing its "
            "policy to maximize cumulative reward."
        ),
    },
    {
        "question": "What role does the reward function play in reinforcement learning?",
        "ground_truth": (
            "The reward function defines the objective of the task by assigning "
            "scalar feedback to states or actions; the agent learns behavior that "
            "maximizes expected cumulative (often discounted) reward, so reward "
            "shaping strongly influences what policy is learned."
        ),
    },
    {
        "question": "How do policy-based methods differ from value-based methods?",
        "ground_truth": (
            "Value-based methods (e.g., Q-learning) learn a value function and "
            "derive a policy from it, while policy-based methods directly "
            "parameterize and optimize the policy via gradient ascent; "
            "actor-critic methods combine both."
        ),
    },
]


def _banner(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def _preflight() -> None:
    if config.PROVIDER == "ollama":
        _preflight_ollama()
    elif config.PROVIDER == "openai":
        if not config.OPENAI_API_KEY:
            print(
                "ERROR: PROVIDER=openai but OPENAI_API_KEY is not set.\n"
                "  -> Add your key to .env, or set PROVIDER=ollama to run locally."
            )
            sys.exit(1)
    else:
        print(f"ERROR: unknown PROVIDER={config.PROVIDER!r} (use 'ollama' or 'openai').")
        sys.exit(1)


def _preflight_ollama() -> None:
    """Verify the Ollama server is up and both required models are present."""
    import json
    import urllib.request

    url = f"{config.OLLAMA_BASE_URL}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            tags = json.load(resp)
    except Exception as exc:
        print(
            f"ERROR: cannot reach Ollama at {config.OLLAMA_BASE_URL} ({exc}).\n"
            "  -> Is it running? Start it with:  ollama serve"
        )
        sys.exit(1)

    installed = {m.get("name", "").split(":")[0] for m in tags.get("models", [])}
    needed = {
        config.OLLAMA_EMBED_MODEL.split(":")[0]: "embeddings",
        config.OLLAMA_LLM_MODEL.split(":")[0]: "LLM (answers + RAGAS)",
    }
    missing = {m: role for m, role in needed.items() if m not in installed}
    if missing:
        print("ERROR: required Ollama model(s) not pulled:")
        for m, role in missing.items():
            print(f"  -> ollama pull {m}      ({role})")
        sys.exit(1)

    print(
        f"Provider: Ollama  |  embed={config.OLLAMA_EMBED_MODEL}  "
        f"llm={config.OLLAMA_LLM_MODEL}"
    )


def main() -> int:
    _preflight()

    # ── 1. Fetch ──────────────────────────────────────────────────────────
    _banner("STEP 1 - Fetch papers from arXiv")
    try:
        papers = fetch_papers()
    except Exception as exc:
        logger.error("Fetch failed: %s", exc)
        return 1
    for i, p in enumerate(papers, 1):
        print(f"  [{i}] {p.title}  ({p.short_id}, {p.source})")

    # ── 2. Chunk ──────────────────────────────────────────────────────────
    _banner("STEP 2 - Chunk documents (512 tokens, 50% overlap)")
    try:
        docs = chunk_papers(papers)
    except Exception as exc:
        logger.error("Chunking failed: %s", exc)
        return 1
    print(f"  Produced {len(docs)} chunks from {len(papers)} papers.")
    save_docs(docs, config.ARXIV_QUERY)  # so query.py can reuse this index

    # ── 3. Embed + index + hybrid retriever ───────────────────────────────
    _banner("STEP 3 - Embed -> Chroma + hybrid (BM25 + semantic) retriever")
    try:
        vectorstore, _ = build_vectorstore(docs, reset=True)
        retriever = build_hybrid_retriever(docs, vectorstore)
    except Exception as exc:
        logger.error("Indexing/retriever build failed: %s", exc)
        return 1
    print("  Vector store + hybrid retriever ready.")

    # ── 4. Answer test queries ────────────────────────────────────────────
    _banner("STEP 4 - Answer 3 test queries")
    llm = get_llm()
    records = []
    for i, item in enumerate(TEST_QUERIES, 1):
        question = item["question"]
        try:
            hits = retriever.invoke(question)
        except Exception as exc:
            logger.error("Retrieval failed for %r: %s", question, exc)
            hits = []
        contexts = [d.page_content for d in hits]
        answer = generate_answer(llm, question, contexts)

        print(f"\n  Q{i}: {question}")
        print(f"  Retrieved {len(contexts)} chunks from: "
              f"{sorted({d.metadata.get('arxiv_id', '?') for d in hits})}")
        print(f"  A{i}: {answer[:400]}{'...' if len(answer) > 400 else ''}")

        records.append(
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": item["ground_truth"],
            }
        )

    # ── 5. RAGAS evaluation ───────────────────────────────────────────────
    _banner("STEP 5 - RAGAS evaluation (context_precision, context_recall)")
    run_ragas_evaluation(records)

    _banner("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
