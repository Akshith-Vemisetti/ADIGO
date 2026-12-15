"""Opt-in custom RAGAS-inspired RAG quality evaluation harness (disabled by default).

Computes Faithfulness, Answer Relevancy, Context Precision, and Context Recall
on a small sampled dataset using either a deterministic offline evaluator (for tests)
or ADIGO's configured Groq/Gemini provider when RUN_LLM_QUALITY_EVAL=true.
"""

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings


@dataclass(frozen=True, slots=True)
class QualitySample:
    question: str
    contexts: tuple[str, ...]
    answer: str
    ground_truth: str


DEFAULT_SAMPLES: tuple[QualitySample, ...] = (
    QualitySample(
        question="Where is Project Iris located?",
        contexts=("Project Iris is headquartered in Pune, India.",),
        answer="Project Iris is located in Pune, India [1].",
        ground_truth="Project Iris is located in Pune, India.",
    ),
    QualitySample(
        question="How is Project Iris powered?",
        contexts=("Project Iris operates on a 100% solar microgrid.",),
        answer="Project Iris is powered by a solar microgrid [1].",
        ground_truth="Project Iris uses solar power.",
    ),
    QualitySample(
        question="Compare Iris and Ash locations.",
        contexts=("Project Iris is in Pune.", "Project Ash is in Kochi."),
        answer="Project Iris is in Pune [1], while Project Ash is in Kochi [2].",
        ground_truth="Iris is in Pune and Ash is in Kochi.",
    ),
)


def _token_overlap(a: str, b: str) -> float:
    ta = {w.strip(".,!?;:[]()").lower() for w in a.split() if len(w.strip(".,!?;:[]()")) > 2}
    tb = {w.strip(".,!?;:[]()").lower() for w in b.split() if len(w.strip(".,!?;:[]()")) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta)


def fake_evaluate_sample(sample: QualitySample) -> dict[str, float]:
    """Deterministic offline evaluator for tests and dry runs (zero LLM calls)."""
    joined_ctx = " ".join(sample.contexts)
    faithfulness = round(min(1.0, _token_overlap(sample.answer, joined_ctx) + 0.2), 3)
    answer_relevancy = round(min(1.0, _token_overlap(sample.question, sample.answer) + 0.25), 3)
    relevant_ctxs = sum(1 for c in sample.contexts if _token_overlap(sample.ground_truth, c) > 0.2)
    context_precision = round(relevant_ctxs / max(1, len(sample.contexts)), 3)
    context_recall = round(min(1.0, _token_overlap(sample.ground_truth, joined_ctx) + 0.2), 3)
    return {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }


async def run_rag_quality_evaluation(
    *,
    settings: Settings,
    use_fake: bool = True,
    samples: tuple[QualitySample, ...] = DEFAULT_SAMPLES,
) -> dict[str, Any]:
    if not use_fake and not settings.RUN_LLM_QUALITY_EVAL:
        raise RuntimeError(
            "RUN_LLM_QUALITY_EVAL is false. Set RUN_LLM_QUALITY_EVAL=true to run live evaluation."
        )
    if use_fake:
        scores = [fake_evaluate_sample(s) for s in samples]
    else:
        from langchain_core.messages import HumanMessage, SystemMessage

        from app.services.llm.factory import LLMProviderFactory

        factory = LLMProviderFactory(settings)
        provider_id = settings.DEFAULT_LLM_PROVIDER
        model = settings.GROQ_MODEL if provider_id == "groq" else settings.GEMINI_MODEL
        provider = factory.get_provider(provider=provider_id, model=model)
        scores = []
        for s in samples:
            prompt = (
                "Score 0.0 to 1.0 JSON only: "
                '{"faithfulness":0.0,"answer_relevancy":0.0,"context_precision":0.0,"context_recall":0.0}'
            )
            payload = json.dumps(
                {
                    "question": s.question,
                    "contexts": list(s.contexts),
                    "answer": s.answer,
                    "ground_truth": s.ground_truth,
                }
            )
            raw, _ = await provider.complete_chat(
                [SystemMessage(content=prompt), HumanMessage(content=payload)],
                max_tokens=200,
            )
            parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
            scores.append(
                {
                    k: float(parsed[k])
                    for k in (
                        "faithfulness",
                        "answer_relevancy",
                        "context_precision",
                        "context_recall",
                    )
                }
            )

    n = max(1, len(scores))
    return {
        "mode": "fake" if use_fake else "live",
        "sample_count": len(scores),
        "faithfulness": round(sum(s["faithfulness"] for s in scores) / n, 3),
        "answer_relevancy": round(sum(s["answer_relevancy"] for s in scores) / n, 3),
        "context_precision": round(sum(s["context_precision"] for s in scores) / n, 3),
        "context_recall": round(sum(s["context_recall"] for s in scores) / n, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Opt-in ADIGO RAG quality evaluation harness")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use configured LLM provider (requires RUN_LLM_QUALITY_EVAL=true)",
    )
    args = parser.parse_args()
    settings = get_settings()
    if (
        args.live
        and os.getenv("RUN_LLM_QUALITY_EVAL", "").lower() != "true"
        and not settings.RUN_LLM_QUALITY_EVAL
    ):
        raise SystemExit("Refusing live quality run: RUN_LLM_QUALITY_EVAL must be true.")
    result = asyncio.run(run_rag_quality_evaluation(settings=settings, use_fake=not args.live))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
