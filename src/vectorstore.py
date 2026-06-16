"""Step 3a — embed documents and store them in Chroma.

Embeds in small batches with retry. A single giant embed call can crash the
local Ollama model runner (observed: connection refused on its /tokenize
endpoint at ~500+ docs), so we feed it bite-sized batches.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document

import config
from src.providers import get_embeddings

logger = logging.getLogger(__name__)


def _add_batch_with_retry(vectorstore: Chroma, batch: List[Document], retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            vectorstore.add_documents(batch)
            return
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 2 * attempt
            logger.warning(
                "Embed batch failed (attempt %d/%d): %s — retrying in %ds",
                attempt, retries, exc, wait,
            )
            time.sleep(wait)


def add_documents(vectorstore: Chroma, docs: List[Document]) -> None:
    """Embed and add `docs` to an existing Chroma store, in batches with retry."""
    batch_size = config.EMBED_BATCH_SIZE
    total = len(docs)
    logger.info("Embedding %d documents into Chroma in batches of %d...", total, batch_size)
    for start in range(0, total, batch_size):
        _add_batch_with_retry(vectorstore, docs[start : start + batch_size])
        logger.info("  indexed %d/%d", min(start + batch_size, total), total)


def build_vectorstore(docs: List[Document], reset: bool = True) -> Tuple[Chroma, object]:
    """Embed `docs` and persist them in a local Chroma collection.

    Returns (vectorstore, embeddings) — embeddings are reused by RAGAS.
    """
    embeddings = get_embeddings()

    if reset and Path(config.CHROMA_DIR).exists():
        logger.info("Resetting existing Chroma store at %s", config.CHROMA_DIR)
        shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)

    vectorstore = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )
    add_documents(vectorstore, docs)
    logger.info("Chroma collection %r ready.", config.COLLECTION_NAME)
    return vectorstore, embeddings
