"""Pure-math unit tests for the hand-rolled retrieval metrics in
`rag.eval.retrieval_metrics`. No API calls, no model loading -- every
expected value below is computed by hand against the formula's definition
(rank starts at 1, `log2(rank + 1)` discounting, etc.), so a rank/indexing
bug would actually fail these rather than silently agreeing with itself.
"""

from __future__ import annotations

import math

import pytest

from rag.eval.retrieval_metrics import (
    aggregate_metrics,
    hit_rate,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_hit_rate():
    assert hit_rate(["a", "b", "c"], {"c", "e"}) == 1.0
    assert hit_rate(["a", "b", "c"], {"z"}) == 0.0
    assert hit_rate([], {"a"}) == 0.0


def test_mrr_first_hit_rank():
    assert mrr(["a", "b", "c"], {"a"}) == 1.0
    assert mrr(["a", "b", "c", "d"], {"b"}) == pytest.approx(1 / 2)
    assert mrr(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert mrr(["a", "b", "c"], {"z"}) == 0.0


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], {"a"}, k=3) == pytest.approx(1 / 3)
    assert precision_at_k(["a", "b", "c", "d"], {"b"}, k=4) == pytest.approx(1 / 4)
    assert precision_at_k(["a", "b"], {"a", "x", "y"}, k=2) == pytest.approx(1 / 2)
    # only the top-k window counts, even if a relevant id appears later
    assert precision_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0
    assert precision_at_k([], {"a"}, k=5) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"a"}, k=3) == 1.0
    assert recall_at_k(["a", "b"], {"a", "b"}, k=1) == pytest.approx(1 / 2)
    assert recall_at_k(["a", "b"], {"a", "x", "y"}, k=2) == pytest.approx(1 / 3)
    # empty relevant set is a guarded edge case, not a ZeroDivisionError
    assert recall_at_k(["a", "b"], set(), k=2) == 0.0


def test_ndcg_at_k_perfect_rank():
    # single relevant id, retrieved first -> DCG == IDCG -> ndcg == 1.0
    assert ndcg_at_k(["a", "b", "c"], {"a"}, k=3) == pytest.approx(1.0)


def test_ndcg_at_k_demoted_rank():
    # single relevant id at rank 2: DCG = 1/log2(3), IDCG = 1/log2(2) = 1
    expected = (1.0 / math.log2(3)) / 1.0
    assert ndcg_at_k(["a", "b", "c", "d"], {"b"}, k=4) == pytest.approx(expected)


def test_ndcg_at_k_multiple_relevant():
    # relevant "a" at rank 1; 3 relevant total, but only 2 fit in the k=2 window
    # DCG = 1/log2(2); IDCG = 1/log2(2) + 1/log2(3) (best case: 2 hits in top 2)
    dcg = 1.0 / math.log2(2)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected = dcg / idcg
    assert ndcg_at_k(["a", "b"], {"a", "x", "y"}, k=2) == pytest.approx(expected)


def test_ndcg_at_k_no_hits_or_no_relevant():
    assert ndcg_at_k(["a", "b"], {"z"}, k=2) == 0.0
    # no relevant ids at all -> IDCG is 0 -> guarded to 0.0, not NaN
    assert ndcg_at_k(["a", "b"], set(), k=2) == 0.0


def test_aggregate_metrics_averages_across_queries():
    per_query = [
        {"hit_rate": 1.0, "mrr": 1.0, "precision": 0.5, "recall": 1.0, "ndcg": 1.0},
        {"hit_rate": 0.0, "mrr": 0.0, "precision": 0.0, "recall": 0.0, "ndcg": 0.0},
    ]
    result = aggregate_metrics(per_query)
    assert result == {
        "hit_rate": pytest.approx(0.5),
        "mrr": pytest.approx(0.5),
        "precision": pytest.approx(0.25),
        "recall": pytest.approx(0.5),
        "ndcg": pytest.approx(0.5),
    }


def test_aggregate_metrics_empty_dataset():
    assert aggregate_metrics([]) == {
        "hit_rate": 0.0,
        "mrr": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "ndcg": 0.0,
    }
