"""Step 3b — hybrid retrieval: BM25 (keyword) + semantic (embedding).

EnsembleRetriever fuses the two ranked lists via Reciprocal Rank Fusion,
weighted by BM25_WEIGHT / SEMANTIC_WEIGHT.
"""
from __future__ import annotations

import logging
from typing import List

from langchain.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

import config

logger = logging.getLogger(__name__)


def build_hybrid_retriever(
    docs: List[Document], vectorstore: Chroma
) -> EnsembleRetriever:
    """Build a BM25 + semantic ensemble retriever over the same documents."""
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = config.RETRIEVER_K

    semantic = vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVER_K})

    ensemble = EnsembleRetriever(
        retrievers=[bm25, semantic],
        weights=[config.BM25_WEIGHT, config.SEMANTIC_WEIGHT],
    )
    logger.info(
        "Hybrid retriever ready (BM25 w=%.2f, semantic w=%.2f, k=%d each).",
        config.BM25_WEIGHT,
        config.SEMANTIC_WEIGHT,
        config.RETRIEVER_K,
    )
    return ensemble
