"""Generation-quality metrics: LlamaIndex's native LLM-as-judge evaluators
first, then an independent RAGAS cross-check.

Per PLAN.md, `FaithfulnessEvaluator` is the core anti-hallucination signal
(is the answer actually entailed by the retrieved context, not just
plausible-sounding); `RelevancyEvaluator` checks the answer/context address
the question at all; `CorrectnessEvaluator` compares against a gold answer.
RAGAS re-implements similar metrics with different prompting/methodology --
running both is a sanity check on whether "faithfulness" numbers agree
across implementations, not a redundant second opinion.

`ragas` is imported lazily, only inside `evaluate_ragas`, so the LlamaIndex
evaluator path in this module works even in environments without it
installed (see the comment in `requirements.txt` on ragas's own heavy,
sometimes hard-to-build transitive dependencies).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from llama_index.core.evaluation import (CorrectnessEvaluator,
                                         FaithfulnessEvaluator,
                                         RelevancyEvaluator)
from llama_index.core.query_engine import RetrieverQueryEngine

from rag.config import settings
from rag.eval.dataset_gen import QAItem
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)


def _throttle() -> None:
    """Sleep between successive LLM calls (query + judge calls add up fast
    across a QA dataset/config sweep and can trip the Gemini free tier's
    per-minute rate limit, "429 RESOURCE_EXHAUSTED"). Set
    `eval_llm_request_delay_seconds` to 0 to disable.
    """
    if settings.eval_llm_request_delay_seconds > 0:
        time.sleep(settings.eval_llm_request_delay_seconds)


@dataclass
class GenerationEvalSummary:
    per_query: list[dict[str, float]]
    aggregate: dict[str, float]


def _aggregate(per_query: list[dict[str, float]], metric_names: list[str]) -> dict[str, float]:
    if not per_query:
        return dict.fromkeys(metric_names, 0.0)
    return {name: sum(r[name] for r in per_query) / len(per_query) for name in metric_names}


def evaluate_faithfulness_relevancy(
    query_engine: RetrieverQueryEngine, qa_dataset: list[QAItem]
) -> GenerationEvalSummary:
    """Runs each query through `query_engine`, then scores the response
    against its own retrieved context with `FaithfulnessEvaluator`
    (grounding) and `RelevancyEvaluator` (query/answer relevance).
    """
    faithfulness_eval = FaithfulnessEvaluator()
    relevancy_eval = RelevancyEvaluator()

    per_query: list[dict[str, float]] = []
    for item in qa_dataset:
        response = query_engine.query(item.query)
        _throttle()
        contexts = [n.node.get_content() for n in response.source_nodes]

        faithfulness_result = faithfulness_eval.evaluate(
            query=item.query, response=str(response), contexts=contexts
        )
        _throttle()
        relevancy_result = relevancy_eval.evaluate(
            query=item.query, response=str(response), contexts=contexts
        )
        _throttle()
        per_query.append(
            {
                "faithfulness": float(faithfulness_result.passing),
                "relevancy": float(relevancy_result.passing),
            }
        )
    return GenerationEvalSummary(
        per_query=per_query, aggregate=_aggregate(per_query, ["faithfulness", "relevancy"])
    )


def evaluate_correctness(
    query_engine: RetrieverQueryEngine, qa_dataset: list[QAItem]
) -> GenerationEvalSummary:
    """Scores each response against its QA row's `gold_answer` with
    `CorrectnessEvaluator` (score is on a 1-5 scale per LlamaIndex's
    default rubric; normalized here to [0, 1] for comparability with the
    other metrics).
    """
    correctness_eval = CorrectnessEvaluator()

    per_query: list[dict[str, float]] = []
    for item in qa_dataset:
        response = query_engine.query(item.query)
        _throttle()
        result = correctness_eval.evaluate(
            query=item.query, response=str(response), reference=item.gold_answer
        )
        _throttle()
        score = (result.score or 0.0) / 5.0
        per_query.append({"correctness": score})
    return GenerationEvalSummary(
        per_query=per_query, aggregate=_aggregate(per_query, ["correctness"])
    )


RAGAS_METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def evaluate_ragas(
    query_engine: RetrieverQueryEngine, qa_dataset: list[QAItem]
) -> GenerationEvalSummary:
    """Independent cross-check of faithfulness/relevancy/context metrics via
    RAGAS, reusing our already-configured `Settings.llm` /
    `Settings.embed_model` (via ragas's LlamaIndex wrappers) rather than
    introducing a second LLM/embedding configuration path.
    """
    try:
        from ragas import EvaluationDataset, SingleTurnSample
        from ragas import evaluate as ragas_evaluate
        from ragas.embeddings import LlamaIndexEmbeddingsWrapper
        from ragas.llms import LlamaIndexLLMWrapper
        from ragas.metrics import (AnswerRelevancy, ContextPrecision,
                                   ContextRecall, Faithfulness)
        from ragas.run_config import RunConfig
    except ImportError as exc:
        raise ImportError(
            "evaluate_ragas requires the optional `ragas` dependency "
            "(`pip install ragas`, see requirements.txt for a Windows/Python 3.14 caveat)."
        ) from exc

    from llama_index.core import Settings as LISettings

    ragas_llm = LlamaIndexLLMWrapper(LISettings.llm)
    ragas_embeddings = LlamaIndexEmbeddingsWrapper(LISettings.embed_model)

    samples = []
    for item in qa_dataset:
        response = query_engine.query(item.query)
        _throttle()
        contexts = [n.node.get_content() for n in response.source_nodes]
        samples.append(
            SingleTurnSample(
                user_input=item.query,
                retrieved_contexts=contexts,
                response=str(response),
                reference=item.gold_answer,
            )
        )

    # max_workers=1: ragas's own executor defaults to 16 concurrent async
    # calls, which fires well past the Gemini free tier's per-minute rate
    # limit ("429 RESOURCE_EXHAUSTED") in one burst -- serialize it instead.
    result = ragas_evaluate(
        dataset=EvaluationDataset(samples=samples),
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=RunConfig(max_workers=1),
    )

    df = result.to_pandas()
    per_query = df[RAGAS_METRIC_NAMES].to_dict(orient="records")
    return GenerationEvalSummary(
        per_query=per_query, aggregate=_aggregate(per_query, RAGAS_METRIC_NAMES)
    )
