"""Persist chunked docs (+ topic) so an index can be reused without re-fetching.

BM25 needs the raw documents in memory, and Chroma only stores embeddings —
so we stash the chunks here to rebuild the full hybrid retriever on relaunch.
"""
from __future__ import annotations

import json
from typing import List, Optional, Tuple

from langchain_core.documents import Document

import config


def save_docs(docs: List[Document], topic: str) -> None:
    payload = {
        "topic": topic,
        "docs": [{"page_content": d.page_content, "metadata": d.metadata} for d in docs],
    }
    config.DOCS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    config.DOCS_CACHE.write_text(json.dumps(payload), encoding="utf-8")


def load_docs() -> Tuple[Optional[str], Optional[List[Document]]]:
    """Return (topic, docs) if a cache exists, else (None, None)."""
    if not config.DOCS_CACHE.exists():
        return None, None
    try:
        payload = json.loads(config.DOCS_CACHE.read_text(encoding="utf-8"))
        docs = [
            Document(page_content=x["page_content"], metadata=x.get("metadata", {}))
            for x in payload.get("docs", [])
        ]
        return payload.get("topic"), (docs or None)
    except Exception:
        return None, None
