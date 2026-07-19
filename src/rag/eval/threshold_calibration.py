"""Pure threshold-sweep logic for calibrating Stage 2b's guardrail
thresholds (`confidence_threshold`/`confidence_threshold_rerank_on`/
`faithfulness_threshold`).

Deliberately generic and model-agnostic: it takes `(score, should_pass)`
pairs -- however those scores were produced (retrieval top-score against
`qa_dataset.jsonl` + `adversarial_queries.jsonl`, or faithfulness score
against grounded/mismatched answer pairs) -- and finds which candidate
threshold best separates the two labels. No model, index, or I/O here, so
it's unit-testable the same way `eval/retrieval_metrics.py`'s formulas are.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ThresholdSweepResult:
    threshold: float
    accuracy: float
    true_positive_rate: float  # fraction of should_pass=True items correctly passed
    true_negative_rate: float  # fraction of should_pass=False items correctly refused


def evaluate_threshold(
    scored_items: list[tuple[float, bool]], threshold: float
) -> ThresholdSweepResult:
    """`scored_items` is a list of (score, should_pass) pairs. A candidate
    threshold "passes" an item iff `score >= threshold`.
    """
    positives = [should_pass for _, should_pass in scored_items if should_pass]
    negatives = [should_pass for _, should_pass in scored_items if not should_pass]

    correct = sum(1 for score, should_pass in scored_items if (score >= threshold) == should_pass)
    accuracy = correct / len(scored_items) if scored_items else 0.0

    true_positives = sum(
        1 for score, should_pass in scored_items if should_pass and score >= threshold
    )
    tpr = true_positives / len(positives) if positives else 0.0

    true_negatives = sum(
        1 for score, should_pass in scored_items if not should_pass and score < threshold
    )
    tnr = true_negatives / len(negatives) if negatives else 0.0

    return ThresholdSweepResult(
        threshold=threshold, accuracy=accuracy, true_positive_rate=tpr, true_negative_rate=tnr
    )


def sweep_thresholds(
    scored_items: list[tuple[float, bool]], candidates: list[float]
) -> list[ThresholdSweepResult]:
    return [evaluate_threshold(scored_items, t) for t in candidates]


def best_threshold(
    results: list[ThresholdSweepResult], metric: str = "accuracy"
) -> ThresholdSweepResult:
    """Highest-`metric` result; ties broken by the smallest threshold (more
    conservative -- refuses less often) among the tied candidates.
    """
    if not results:
        raise ValueError("results is empty -- nothing to select a best threshold from.")
    return max(results, key=lambda r: (getattr(r, metric), -r.threshold))


def candidate_thresholds(scores: list[float], num_steps: int = 50) -> list[float]:
    """A reasonable default sweep grid: `num_steps` evenly spaced values
    spanning the observed score range (with a small margin on each end so
    the extremes are also tested as thresholds).
    """
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if lo == hi:
        return [lo]
    margin = (hi - lo) * 0.05
    lo, hi = lo - margin, hi + margin
    step = (hi - lo) / (num_steps - 1)
    return [lo + i * step for i in range(num_steps)]
