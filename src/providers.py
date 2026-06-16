"""Provider factory — embeddings + chat LLM, switchable via config.PROVIDER.

Keeps OpenAI/Ollama selection in ONE place so the rest of the pipeline never
imports a provider directly.
"""
from __future__ import annotations

import logging

import config

logger = logging.getLogger(__name__)


def get_embeddings():
    """Return an embeddings object for the configured provider."""
    if config.PROVIDER == "ollama":
        from langchain_ollama import OllamaEmbeddings

        logger.info("Embeddings: Ollama %s", config.OLLAMA_EMBED_MODEL)
        return OllamaEmbeddings(
            model=config.OLLAMA_EMBED_MODEL, base_url=config.OLLAMA_BASE_URL
        )

    from langchain_openai import OpenAIEmbeddings

    logger.info("Embeddings: OpenAI %s", config.EMBEDDING_MODEL)
    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL)


def get_chat_llm(temperature: float = 0.0):
    """Return a chat LLM for the configured provider (answers + RAGAS judge)."""
    if config.PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        logger.info("LLM: Ollama %s", config.OLLAMA_LLM_MODEL)
        return ChatOllama(
            model=config.OLLAMA_LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    logger.info("LLM: OpenAI %s", config.LLM_MODEL)
    return ChatOpenAI(model=config.LLM_MODEL, temperature=temperature)
