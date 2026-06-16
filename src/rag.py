"""Step 4 — answer queries from retrieved context (a minimal RAG chain)."""
from __future__ import annotations

import logging
from typing import List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.providers import get_chat_llm

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are a research assistant. Answer the question using ONLY the provided "
    "context from academic papers. If the context is insufficient, say so plainly. "
    "Be concise and precise."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
)


def get_llm():
    return get_chat_llm(temperature=0)


def generate_answer(llm, question: str, contexts: List[str]) -> str:
    """Generate an answer grounded in `contexts`."""
    context_text = "\n\n---\n\n".join(contexts) if contexts else "(no context retrieved)"
    chain = _PROMPT | llm | StrOutputParser()
    try:
        return chain.invoke({"context": context_text, "question": question})
    except Exception as exc:
        logger.error("Answer generation failed: %s", exc)
        return f"(answer generation failed: {exc})"
