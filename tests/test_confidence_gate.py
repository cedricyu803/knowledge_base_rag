"""Pure unit tests for `rag.guardrails.confidence_gate.check_confidence`.

No model, no index, no API calls -- hand-built `NodeWithScore` lists only,
same style as `test_retrieval_metrics.py`.
"""

from __future__ import annotations

from llama_index.core.schema import NodeWithScore, TextNode

from rag.guardrails.confidence_gate import check_confidence


def _node(score: float | None) -> NodeWithScore:
    return NodeWithScore(node=TextNode(text="x"), score=score)


def test_passes_when_top_score_above_threshold():
    verdict = check_confidence([_node(0.8), _node(0.3)], threshold=0.5)
    assert verdict.passed is True
    assert verdict.top_score == 0.8
    assert verdict.threshold == 0.5
    assert verdict.num_nodes_retrieved == 2


def test_fails_when_top_score_below_threshold():
    verdict = check_confidence([_node(0.4), _node(0.1)], threshold=0.5)
    assert verdict.passed is False
    assert verdict.top_score == 0.4


def test_boundary_score_equal_to_threshold_passes():
    verdict = check_confidence([_node(0.5)], threshold=0.5)
    assert verdict.passed is True


def test_empty_node_list_fails():
    verdict = check_confidence([], threshold=0.5)
    assert verdict.passed is False
    assert verdict.top_score is None
    assert verdict.num_nodes_retrieved == 0


def test_ignores_none_scores_when_a_real_score_exists():
    verdict = check_confidence([_node(None), _node(0.6)], threshold=0.5)
    assert verdict.passed is True
    assert verdict.top_score == 0.6


def test_all_none_scores_fails():
    verdict = check_confidence([_node(None), _node(None)], threshold=0.5)
    assert verdict.passed is False
    assert verdict.top_score is None
    assert verdict.num_nodes_retrieved == 2


def test_handles_negative_scores_and_thresholds():
    # check_confidence doesn't assume any particular score range -- it's a
    # plain `>=` comparison, so this should behave sanely even outside the
    # [0, 1] range actual retrieval/rerank scores happen to live in.
    verdict = check_confidence([_node(-2.0), _node(-8.0)], threshold=-5.0)
    assert verdict.passed is True
    assert verdict.top_score == -2.0
