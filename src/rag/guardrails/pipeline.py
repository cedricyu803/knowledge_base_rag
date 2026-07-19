"""Orchestrates the guardrail pipeline: confidence gate -> generate -> verify
-> regenerate once (stricter prompt) if needed -> accept/fallback.

`RetrieverQueryEngine.retrieve()`/`.synthesize()` are called directly
instead of `.query()` (which just chains them) so the confidence gate can
inspect post-retrieval, post-rerank scores *before* any LLM call is made --
no changes needed to `query_engine.py`/`retrieval/hybrid.py` for this.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import NodeWithScore, QueryBundle

from rag.config import ResponseMode, Settings, settings
from rag.generation.prompts import REFUSAL_MESSAGE, STRICT_QA_TEMPLATE, STRICT_REFINE_TEMPLATE
from rag.generation.synthesizer import build_synthesizer
from rag.guardrails.confidence_gate import check_confidence
from rag.guardrails.faithfulness_check import score_faithfulness
from rag.guardrails.types import FaithfulnessVerdict, GuardrailAction, GuardrailResponse

# Both injectable so `tests/test_pipeline.py` can exercise the branching
# logic below (gate refuses / passes first try / regenerates then passes /
# regenerates then falls back) without loading a real model or making a
# real LLM call for the regeneration attempt.
FaithfulnessScorer = Callable[[str, str, str], float]
RegenerateFn = Callable[[QueryBundle, list[NodeWithScore], ResponseMode], object]


def _default_regenerate(
    query_bundle: QueryBundle, nodes: list[NodeWithScore], response_mode: ResponseMode
) -> object:
    """Real regeneration: rebuilds the synthesizer with the stricter
    prompt templates (same nodes reused, no re-retrieval) and calls the
    LLM again.
    """
    strict_synthesizer = build_synthesizer(
        response_mode, STRICT_QA_TEMPLATE, STRICT_REFINE_TEMPLATE
    )
    return strict_synthesizer.synthesize(query=query_bundle, nodes=nodes)


def _faithfulness_verdict(score: float, threshold: float, model_name: str) -> FaithfulnessVerdict:
    return FaithfulnessVerdict(
        passed=score >= threshold, score=score, threshold=threshold, model_name=model_name
    )


def answer_query(
    query_engine: RetrieverQueryEngine,
    query: str,
    s: Settings = settings,
    faithfulness_scorer: FaithfulnessScorer = score_faithfulness,
    regenerate_fn: RegenerateFn = _default_regenerate,
) -> GuardrailResponse:
    """Run one query through the full guardrail pipeline.

    With `guardrail_max_regeneration_attempts=1` (the default): the normal
    template always runs once; if its faithfulness check fails, exactly one
    regeneration with the stricter template is attempted before falling
    back to the refusal message.
    """
    query_bundle = QueryBundle(query)

    t0 = time.perf_counter()
    nodes = query_engine.retrieve(query_bundle)  # retrieval + reranker, no LLM call
    t_retrieval = time.perf_counter() - t0

    threshold = s.confidence_threshold_rerank_on if s.rerank_enabled else s.confidence_threshold
    gate = check_confidence(nodes, threshold)
    if not gate.passed:
        return GuardrailResponse(
            query=query,
            action=GuardrailAction.REFUSED_LOW_CONFIDENCE,
            answer=REFUSAL_MESSAGE,
            source_nodes=nodes,
            gate_verdict=gate,
            faithfulness_verdicts=[],
            num_generation_attempts=0,
            latency_ms={"retrieval": t_retrieval * 1000, "total": t_retrieval * 1000},
        )

    context = "\n\n".join(n.node.get_content() for n in nodes)

    t_gen0 = time.perf_counter()
    response = query_engine.synthesize(query_bundle, nodes)
    attempts = 1
    score = faithfulness_scorer(str(response), context, s.faithfulness_model)
    verdict = _faithfulness_verdict(score, s.faithfulness_threshold, s.faithfulness_model)
    verdicts = [verdict]

    while (
        not verdict.passed
        and s.guardrail_regenerate_on_faithfulness_fail
        and attempts <= s.guardrail_max_regeneration_attempts
    ):
        response = regenerate_fn(query_bundle, nodes, s.response_mode)
        attempts += 1
        score = faithfulness_scorer(str(response), context, s.faithfulness_model)
        verdict = _faithfulness_verdict(score, s.faithfulness_threshold, s.faithfulness_model)
        verdicts.append(verdict)
    t_generation = time.perf_counter() - t_gen0

    action = (
        GuardrailAction.ANSWERED if verdict.passed else GuardrailAction.REFUSED_LOW_FAITHFULNESS
    )
    answer = str(response) if verdict.passed else REFUSAL_MESSAGE

    return GuardrailResponse(
        query=query,
        action=action,
        answer=answer,
        source_nodes=nodes,
        gate_verdict=gate,
        faithfulness_verdicts=verdicts,
        num_generation_attempts=attempts,
        latency_ms={
            "retrieval": t_retrieval * 1000,
            "generation": t_generation * 1000,
            "total": (t_retrieval + t_generation) * 1000,
        },
    )
