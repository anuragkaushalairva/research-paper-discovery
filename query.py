"""Interactive paper Q&A — fetch a topic AND/OR add your own papers, then ask.

Run:  python query.py

Flow:
  1. Reuse the last index, or build a new one from:
       - an arXiv topic (set how many papers, or 0 to skip arXiv entirely), and/or
       - your own files (.pdf / .txt / .md, or a folder of them).
  2. Ask questions in a loop. Answers are grounded in retrieved chunks and show
     which papers they came from.

In the question loop:
  add       -> add more of your own papers to the current index (no re-fetch)
  topic     -> rebuild the index from a new topic and/or your own papers
  exit      -> quit
  <anything else> -> treated as a question
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional

# Force UTF-8 on Windows so paper text / unicode prints cleanly.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

logging.basicConfig(level=logging.WARNING)

import config
from langchain_chroma import Chroma
from src.chunking import chunk_papers
from src.doc_cache import load_docs, save_docs
from src.fetch import fetch_papers, load_local_papers
from src.hybrid_search import build_hybrid_retriever
from src.providers import get_embeddings
from src.rag import generate_answer, get_llm
from src.vectorstore import add_documents, build_vectorstore


def _existing_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=config.CHROMA_DIR,
    )


def _split_paths(raw: str) -> List[str]:
    return [s for s in raw.split(";") if s.strip()]


def _ask_paths(prompt: str) -> List[str]:
    raw = input(prompt).strip()
    return _split_paths(raw)


def _ask_topic_spec():
    """Prompt for topic, paper count, and optional local paper paths."""
    topic = input(f"\narXiv topic [default: {config.ARXIV_QUERY}]: ").strip()
    if not topic:
        topic = config.ARXIV_QUERY
    raw = input(f"How many arXiv papers? (0 to skip arXiv) [default: {config.NUM_PAPERS}]: ").strip()
    try:
        num = int(raw) if raw else config.NUM_PAPERS
    except ValueError:
        num = config.NUM_PAPERS
    num = max(0, num)
    paths = _ask_paths(
        "Add your own papers? file/folder paths separated by ';' (blank to skip): "
    )
    return topic, num, paths


def _index(topic: str, num_papers: int, local_paths: List[str]) -> Optional[dict]:
    """Build a fresh index from arXiv papers and/or local files."""
    papers = []
    if num_papers > 0:
        print(f"\nFetching {num_papers} papers on '{topic}' from arXiv...")
        try:
            papers += fetch_papers(query=topic, max_results=num_papers, use_full_text=True)
        except Exception as exc:
            print(f"  arXiv fetch failed ({exc}); continuing with local papers only.")
    if local_paths:
        print("Loading your papers...")
        papers += load_local_papers(local_paths)

    if not papers:
        print("No papers to index (no arXiv results and no readable local files).\n")
        return None

    for i, p in enumerate(papers, 1):
        print(f"  [{i}] {p.title[:70]}  ({p.source})")

    docs = chunk_papers(papers)
    print(f"Chunked into {len(docs)} pieces. Embedding + indexing (please wait)...")
    vectorstore, _ = build_vectorstore(docs, reset=True)
    retriever = build_hybrid_retriever(docs, vectorstore)
    save_docs(docs, topic)
    print("Index ready.\n")
    return {"topic": topic, "docs": docs, "vs": vectorstore, "retriever": retriever}


def _append(state: dict, local_paths: List[str]) -> dict:
    """Add user papers to the current index without re-fetching arXiv."""
    if not local_paths:
        print("Nothing added.\n")
        return state
    papers = load_local_papers(local_paths)
    if not papers:
        print("No readable papers found at those paths.\n")
        return state

    new_docs = chunk_papers(papers)
    print(f"Adding {len(new_docs)} chunks from {len(papers)} paper(s) to the index...")
    add_documents(state["vs"], new_docs)
    state["docs"] = state["docs"] + new_docs
    state["retriever"] = build_hybrid_retriever(state["docs"], state["vs"])
    save_docs(state["docs"], state["topic"])
    print(f"Done. Index now holds {len(state['docs'])} chunks.\n")
    return state


def _select_initial() -> Optional[dict]:
    cached_topic, cached_docs = load_docs()
    if cached_docs and Path(config.CHROMA_DIR).exists():
        ans = input(
            f"Found an existing index for '{cached_topic}' "
            f"({len(cached_docs)} chunks). Reuse it? [Y/n]: "
        ).strip().lower()
        if ans in ("", "y", "yes"):
            print("Loading existing index (no re-download)...")
            vs = _existing_vectorstore()
            return {
                "topic": cached_topic,
                "docs": cached_docs,
                "vs": vs,
                "retriever": build_hybrid_retriever(cached_docs, vs),
            }

    topic, num, paths = _ask_topic_spec()
    return _index(topic, num, paths)


def main() -> None:
    print("=" * 64)
    print(" Research Paper Q&A  —  ask questions about arXiv + your own papers")
    print("=" * 64)

    state = _select_initial()
    if state is None:
        print("Nothing indexed — exiting.")
        return

    llm = get_llm()
    print(f"Topic: {state['topic']!r}  |  {len(state['docs'])} chunks indexed")
    print("Commands:  'add' = add your papers   'topic' = rebuild   'exit' = quit\n")

    while True:
        try:
            user = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user:
            continue
        if user.lower() in ("exit", "quit", "q"):
            print("Bye.")
            break
        if user.lower() in ("topic", "/topic", ":topic"):
            topic, num, paths = _ask_topic_spec()
            new = _index(topic, num, paths)
            if new:
                state = new
                print(f"Topic: {state['topic']!r}  |  {len(state['docs'])} chunks\n")
            continue
        if user.lower() in ("add", "/add", ":add"):
            paths = _ask_paths("Paths to add (file/folder, ';'-separated): ")
            state = _append(state, paths)
            continue

        # Treat as a question.
        try:
            hits = state["retriever"].invoke(user)
            contexts = [d.page_content for d in hits]
            answer = generate_answer(llm, user, contexts)
            sources = sorted({d.metadata.get("arxiv_id", "?") for d in hits})
            print(f"\nA: {answer}")
            print(f"   (from {len(contexts)} chunks in: {sources})\n")
        except Exception as exc:
            print(f"Error answering: {exc}\n")


if __name__ == "__main__":
    main()
