"""Pure control-flow tests for `rag.guardrails.pipeline.answer_query`.

A stub query engine (fake `.retrieve()`/`.synthesize()`) and an injected
fake `faithfulness_scorer`/`regenerate_fn` stand in for the real retriever,
LLM, and cross-encoder -- these tests exercise branching only (gate
refuses / passes first try / regenerates then passes / regenerates then
falls back / regeneration disabled), no real model or LLM call anywhere.
"""

from __future__ import annotations

from llama_index.core.schema import NodeWithScore, TextNode

from rag.config import Settings
from rag.generation.prompts import REFUSAL_MESSAGE
from rag.guardrails.pipeline import answer_query
from rag.guardrails.types import GuardrailAction


class _StubQueryEngine:
    """Duck-types `RetrieverQueryEngine.retrieve()`/`.synthesize()`."""

    def __init__(self, nodes: list[NodeWithScore], first_pass_answer: str = "first pass answer"):
        self._nodes = nodes
        self._first_pass_answer = first_pass_answer
        self.synthesize_calls = 0

    def retrieve(self, query_bundle):
        return self._nodes

    def synthesize(self, query_bundle, nodes):
        self.synthesize_calls += 1
        return self._first_pass_answer


def _nodes(*scores: float) -> list[NodeWithScore]:
    return [NodeWithScore(node=TextNode(text="context"), score=s) for s in scores]


def _settings(**overrides) -> Settings:
    defaults = dict(
        confidence_threshold=0.5,
        confidence_threshold_rerank_on=0.5,
        faithfulness_threshold=0.5,
        guardrail_regenerate_on_faithfulness_fail=True,
        guardrail_max_regeneration_attempts=1,
    )
    return Settings(**{**defaults, **overrides})


def _scripted_scorer(scores: list[float]):
    calls = iter(scores)

    def scorer(answer: str, context: str, model_name: str) -> float:
        return next(calls)

    return scorer


def _scripted_regenerate(text: str = "regenerated answer"):
    def regenerate_fn(query_bundle, nodes, response_mode):
        return text

    return regenerate_fn


def test_gate_refuses_without_calling_llm():
    engine = _StubQueryEngine(_nodes(0.1, 0.2))  # below threshold=0.5
    result = answer_query(engine, "some question", s=_settings())

    assert result.action == GuardrailAction.REFUSED_LOW_CONFIDENCE
    assert result.answer == REFUSAL_MESSAGE
    assert result.num_generation_attempts == 0
    assert result.faithfulness_verdicts == []
    assert engine.synthesize_calls == 0  # no LLM call made


def test_passes_first_try_when_faithfulness_ok():
    engine = _StubQueryEngine(_nodes(0.9), first_pass_answer="a well-grounded answer")
    scorer = _scripted_scorer([0.8])  # passes threshold=0.5 immediately

    result = answer_query(engine, "some question", s=_settings(), faithfulness_scorer=scorer)

    assert result.action == GuardrailAction.ANSWERED
    assert result.answer == "a well-grounded answer"
    assert result.num_generation_attempts == 1
    assert len(result.faithfulness_verdicts) == 1
    assert result.faithfulness_verdicts[0].passed is True
    assert engine.synthesize_calls == 1


def test_regenerates_once_then_passes():
    engine = _StubQueryEngine(_nodes(0.9))
    scorer = _scripted_scorer([0.2, 0.7])  # fails, then passes on retry
    regenerate_fn = _scripted_regenerate("stricter, better-grounded answer")

    result = answer_query(
        engine,
        "some question",
        s=_settings(),
        faithfulness_scorer=scorer,
        regenerate_fn=regenerate_fn,
    )

    assert result.action == GuardrailAction.ANSWERED
    assert result.answer == "stricter, better-grounded answer"
    assert result.num_generation_attempts == 2
    assert [v.passed for v in result.faithfulness_verdicts] == [False, True]


def test_regenerates_once_then_falls_back():
    engine = _StubQueryEngine(_nodes(0.9))
    scorer = _scripted_scorer([0.1, 0.2])  # fails both times
    regenerate_fn = _scripted_regenerate("still unfaithful answer")

    result = answer_query(
        engine,
        "some question",
        s=_settings(),
        faithfulness_scorer=scorer,
        regenerate_fn=regenerate_fn,
    )

    assert result.action == GuardrailAction.REFUSED_LOW_FAITHFULNESS
    assert result.answer == REFUSAL_MESSAGE
    assert result.num_generation_attempts == 2
    assert [v.passed for v in result.faithfulness_verdicts] == [False, False]


def test_regeneration_disabled_falls_back_after_first_failure():
    engine = _StubQueryEngine(_nodes(0.9))
    scorer = _scripted_scorer([0.1])  # would pass on a hypothetical retry, but disabled

    result = answer_query(
        engine,
        "some question",
        s=_settings(guardrail_regenerate_on_faithfulness_fail=False),
        faithfulness_scorer=scorer,
    )

    assert result.action == GuardrailAction.REFUSED_LOW_FAITHFULNESS
    assert result.num_generation_attempts == 1
    assert engine.synthesize_calls == 1


def test_confidence_threshold_switches_when_rerank_enabled():
    engine = _StubQueryEngine(_nodes(0.6))  # above confidence_threshold_rerank_on
    s = _settings(
        rerank_enabled=True, confidence_threshold=0.99, confidence_threshold_rerank_on=0.5
    )
    scorer = _scripted_scorer([0.8])

    result = answer_query(engine, "some question", s=s, faithfulness_scorer=scorer)

    assert result.action == GuardrailAction.ANSWERED
    assert result.gate_verdict.threshold == 0.5
