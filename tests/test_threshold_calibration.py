"""Pure-math unit tests for `rag.eval.threshold_calibration`. No model, no
I/O -- every expected value below is computed by hand against hand-built
(score, should_pass) pairs, same style as `test_retrieval_metrics.py`.
"""

from __future__ import annotations

import pytest

from rag.eval.threshold_calibration import (
    best_threshold,
    candidate_thresholds,
    evaluate_threshold,
    sweep_thresholds,
)

# Clean separation: should_pass=True items score >= 0.6, should_pass=False
# items score <= 0.4. Anything in [0.41, 0.59] perfectly separates them.
SEPARABLE_ITEMS: list[tuple[float, bool]] = [
    (0.9, True),
    (0.7, True),
    (0.6, True),
    (0.4, False),
    (0.3, False),
    (0.1, False),
]


def test_evaluate_threshold_perfect_separation():
    result = evaluate_threshold(SEPARABLE_ITEMS, threshold=0.5)
    assert result.accuracy == pytest.approx(1.0)
    assert result.true_positive_rate == pytest.approx(1.0)
    assert result.true_negative_rate == pytest.approx(1.0)


def test_evaluate_threshold_boundary_is_inclusive_pass():
    # score == threshold counts as passing.
    result = evaluate_threshold(SEPARABLE_ITEMS, threshold=0.6)
    assert result.true_positive_rate == pytest.approx(1.0)


def test_evaluate_threshold_too_high_misses_true_positives():
    # threshold above every should_pass score -> 0 true positives.
    result = evaluate_threshold(SEPARABLE_ITEMS, threshold=0.95)
    assert result.true_positive_rate == pytest.approx(0.0)
    assert result.true_negative_rate == pytest.approx(1.0)
    # 3 should_pass=True items now wrongly refused, 3 should_pass=False items correctly refused
    assert result.accuracy == pytest.approx(3 / 6)


def test_evaluate_threshold_too_low_admits_false_positives():
    # threshold below every should_pass=False score -> 0 true negatives.
    result = evaluate_threshold(SEPARABLE_ITEMS, threshold=0.05)
    assert result.true_negative_rate == pytest.approx(0.0)
    assert result.true_positive_rate == pytest.approx(1.0)
    assert result.accuracy == pytest.approx(3 / 6)


def test_evaluate_threshold_empty_items():
    result = evaluate_threshold([], threshold=0.5)
    assert result.accuracy == 0.0
    assert result.true_positive_rate == 0.0
    assert result.true_negative_rate == 0.0


def test_sweep_thresholds_returns_one_result_per_candidate():
    results = sweep_thresholds(SEPARABLE_ITEMS, candidates=[0.2, 0.5, 0.8])
    assert [r.threshold for r in results] == [0.2, 0.5, 0.8]


def test_best_threshold_picks_perfect_separator():
    results = sweep_thresholds(SEPARABLE_ITEMS, candidates=[0.2, 0.5, 0.8, 0.95])
    best = best_threshold(results)
    # 0.5 and 0.8 both give perfect accuracy on this separable set; the
    # smaller (more conservative -- refuses less) one should win the tie.
    assert best.accuracy == pytest.approx(1.0)
    assert best.threshold == 0.5


def test_best_threshold_raises_on_empty_results():
    with pytest.raises(ValueError):
        best_threshold([])


def test_candidate_thresholds_spans_observed_range():
    thresholds = candidate_thresholds([0.1, 0.5, 0.9], num_steps=10)
    assert len(thresholds) == 10
    assert thresholds[0] < 0.1
    assert thresholds[-1] > 0.9
    assert thresholds == sorted(thresholds)


def test_candidate_thresholds_single_value():
    assert candidate_thresholds([0.5], num_steps=10) == [0.5]


def test_candidate_thresholds_empty():
    assert candidate_thresholds([], num_steps=10) == []
