"""Step 2 — split papers into 512-token chunks with 50% overlap.

Uses a tiktoken-backed splitter so chunk_size is measured in *tokens*
(matching the embedding model's unit), not characters.
"""
from __future__ import annotations

import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from src.fetch import Paper

logger = logging.getLogger(__name__)


def _build_splitter() -> RecursiveCharacterTextSplitter:
    # from_tiktoken_encoder => chunk_size / overlap are counted in tokens.
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )


def chunk_papers(papers: List[Paper]) -> List[Document]:
    """Return LangChain Documents, each tagged with source paper metadata."""
    splitter = _build_splitter()
    docs: List[Document] = []

    for paper in papers:
        if not paper.text.strip():
            logger.warning("Skipping %s: empty text.", paper.short_id)
            continue

        chunks = splitter.split_text(paper.text)
        for i, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "arxiv_id": paper.short_id,
                        "title": paper.title,
                        "authors": ", ".join(paper.authors[:5]),
                        "published": paper.published,
                        "pdf_url": paper.pdf_url,
                        "source_type": paper.source,
                        "chunk_index": i,
                    },
                )
            )

    if not docs:
        raise RuntimeError("Chunking produced 0 documents — nothing to index.")

    logger.info(
        "Chunked %d papers into %d documents (size=%d tok, overlap=%d tok).",
        len(papers),
        len(docs),
        config.CHUNK_SIZE,
        config.CHUNK_OVERLAP,
    )
    return docs
