"""Hand-implemented retrieval metrics, cross-checked against LlamaIndex's
built-in `RetrieverEvaluator`.

Per PLAN.md, these formulas are simple enough to be worth implementing by
hand once so the mechanics are visible (what "relevant" and "rank" actually
mean per metric), then cross-checking the same numbers against a packaged
implementation as a sanity check that the hand-rolled version isn't subtly
wrong.

All metrics take a *ranked* list of retrieved node ids and a set of
relevant node ids for one query, and return a score in [0, 1].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from llama_index.core.evaluation import RetrieverEvaluator
from llama_index.core.retrievers import BaseRetriever

from rag.eval.dataset_gen import QAItem
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)

METRIC_NAMES = ["hit_rate", "mrr", "precision", "recall", "ndcg"]


def hit_rate(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1.0 if any relevant node was retrieved at all, else 0.0."""
    return 1.0 if any(rid in relevant_ids for rid in retrieved_ids) else 0.0


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Reciprocal rank of the first relevant hit (1/1, 1/2, ...), 0.0 if none."""
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-k retrieved nodes that are relevant."""
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of all relevant nodes that appear in the top-k retrieved."""
    if not relevant_ids:
        return 0.0
    hits = sum(1 for rid in retrieved_ids[:k] if rid in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain with binary relevance:
    DCG = sum(rel_i / log2(rank_i + 1)) over the top-k, normalized by the
    ideal DCG (all relevant nodes ranked first).
    """
    top_k = retrieved_ids[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1) for rank, rid in enumerate(top_k, start=1) if rid in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def score_query(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> dict[str, float]:
    return {
        "hit_rate": hit_rate(retrieved_ids, relevant_ids),
        "mrr": mrr(retrieved_ids, relevant_ids),
        "precision": precision_at_k(retrieved_ids, relevant_ids, k),
        "recall": recall_at_k(retrieved_ids, relevant_ids, k),
        "ndcg": ndcg_at_k(retrieved_ids, relevant_ids, k),
    }


def aggregate_metrics(per_query_results: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric across all queries."""
    if not per_query_results:
        return dict.fromkeys(METRIC_NAMES, 0.0)
    return {
        name: sum(r[name] for r in per_query_results) / len(per_query_results)
        for name in METRIC_NAMES
    }


@dataclass
class RetrievalEvalSummary:
    per_query: list[dict[str, float]]
    aggregate: dict[str, float]


def evaluate_retriever(
    retriever: BaseRetriever, qa_dataset: list[QAItem], k: int | None = None
) -> RetrievalEvalSummary:
    """Hand-rolled metrics: run the retriever over every QA row and score
    the ranked node ids it returns against that row's `relevant_node_ids`.

    `k` defaults to however many nodes the retriever actually returned for
    each query (i.e. its configured `similarity_top_k`) -- matching how
    LlamaIndex's own `RetrieverEvaluator` metrics behave (no explicit `k`
    argument, they score the full retrieved list) -- so the two are a fair
    apples-to-apples comparison in `evaluate_retriever_llamaindex` below.
    """
    per_query: list[dict[str, float]] = []
    for item in qa_dataset:
        nodes_with_scores = retriever.retrieve(item.query)
        retrieved_ids = [nws.node.node_id for nws in nodes_with_scores]
        query_k = k if k is not None else len(retrieved_ids)
        per_query.append(score_query(retrieved_ids, set(item.relevant_node_ids), query_k))
    return RetrievalEvalSummary(per_query=per_query, aggregate=aggregate_metrics(per_query))


def evaluate_retriever_llamaindex(
    retriever: BaseRetriever, qa_dataset: list[QAItem] = None, k: int | None = None
) -> RetrievalEvalSummary:
    """Cross-check: same dataset, scored via LlamaIndex's own
    `RetrieverEvaluator` instead of the hand-rolled functions above.
    """
    evaluator = RetrieverEvaluator.from_metric_names(METRIC_NAMES, retriever=retriever)
    per_query: list[dict[str, float]] = []
    for item in qa_dataset:
        result = evaluator.evaluate(query=item.query, expected_ids=item.relevant_node_ids)
        per_query.append({name: result.metric_dict[name].score for name in METRIC_NAMES})
    return RetrievalEvalSummary(per_query=per_query, aggregate=aggregate_metrics(per_query))
