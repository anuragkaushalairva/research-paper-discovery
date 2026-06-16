"""Step 5 — evaluate retrieval quality with RAGAS.

Metrics (both reference-based):
  * context_precision -> LLMContextPrecisionWithReference
        Are the retrieved chunks relevant/ranked well, given the reference answer?
  * context_recall    -> LLMContextRecall
        Can the reference answer be attributed to the retrieved chunks?

Targets ragas >= 0.2. Isolated in a try/except so a RAGAS/version hiccup
never blocks the rest of the demo.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import config

logger = logging.getLogger(__name__)


def run_ragas_evaluation(records: List[Dict]) -> None:
    """`records`: list of dicts with keys question, answer, contexts, ground_truth."""
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.dataset_schema import SingleTurnSample
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import LLMContextRecall, LLMContextPrecisionWithReference
        from ragas.run_config import RunConfig

        from src.providers import get_chat_llm, get_embeddings
    except Exception as exc:
        logger.error("RAGAS import failed (%s). Skipping evaluation.", exc)
        print("  [!] RAGAS unavailable — skipping. Install with: pip install ragas")
        return

    # context_precision grades EACH context with its own LLM call, so cap the
    # number of contexts to keep local-model evaluation tractable.
    max_ctx = config.RAGAS_MAX_CONTEXTS
    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"][:max_ctx],
            reference=r["ground_truth"],
        )
        for r in records
    ]
    dataset = EvaluationDataset(samples=samples)

    judge_llm = LangchainLLMWrapper(get_chat_llm(temperature=0))
    judge_emb = LangchainEmbeddingsWrapper(get_embeddings())

    metrics = [LLMContextPrecisionWithReference(), LLMContextRecall()]

    # A single local Ollama instance can't serve 16 concurrent calls — RAGAS's
    # default fan-out makes every call slow and trips the 180s timeout. Serialize
    # the work and extend the timeout so a slow 8B judge can finish.
    run_config = RunConfig(
        timeout=config.RAGAS_TIMEOUT,
        max_workers=config.RAGAS_MAX_WORKERS,
        max_retries=2,
    )

    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=judge_llm,
            embeddings=judge_emb,
            run_config=run_config,
        )
    except Exception as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        print(f"  [!] RAGAS evaluation errored: {exc}")
        return

    _print_results(result)


def _print_results(result) -> None:
    print("\n  Aggregate scores:")
    # EvaluationResult behaves like a mapping of metric -> mean score.
    try:
        for metric, score in dict(result).items():
            print(f"    {metric:<40} {score:.4f}")
    except Exception:
        print(f"    {result}")

    # Per-query breakdown.
    try:
        df = result.to_pandas()
        numeric_cols = [c for c in df.columns if df[c].dtype.kind in "fi"]
        print("\n  Per-query:")
        for i, row in df.iterrows():
            q = str(row.get("user_input", f"query {i}"))[:70]
            scores = "  ".join(f"{c}={row[c]:.3f}" for c in numeric_cols)
            print(f"    [{i + 1}] {q}\n        {scores}")
    except Exception as exc:
        logger.debug("Could not render per-query table: %s", exc)
