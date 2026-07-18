"""Pre-generation guardrail: refuse before ever calling the LLM if the top
retrieved-node score doesn't clear a tuned threshold.

`RetrieverQueryEngine.retrieve()` returns nodes post-reranking (if
`rerank_enabled`) already, so `check_confidence` only has to look at
`NodeWithScore.score` -- no retrieval logic lives here, this module is pure
scoring/decision logic and has no model or I/O dependency, which is what
makes it unit-testable without an index or an API key.
"""

from __future__ import annotations

from llama_index.core.schema import NodeWithScore

from rag.guardrails.types import ConfidenceGateVerdict


def check_confidence(nodes: list[NodeWithScore], threshold: float) -> ConfidenceGateVerdict:
    """Pass iff the highest-scoring retrieved node clears `threshold`.

    Uses `max(score)` rather than assuming `nodes[0]` is already sorted --
    `QueryFusionRetriever`'s relative-score fusion and
    `SentenceTransformerRerank.postprocess_nodes` both return
    descending-sorted lists in practice, but this doesn't rely on that.
    `None` scores (shouldn't happen post-retrieval, but not guaranteed by
    the type) are ignored rather than treated as 0 or crashing.
    """
    scores = [n.score for n in nodes if n.score is not None]
    top_score = max(scores) if scores else None
    passed = top_score is not None and top_score >= threshold
    return ConfidenceGateVerdict(
        passed=passed,
        top_score=top_score,
        threshold=threshold,
        num_nodes_retrieved=len(nodes),
    )
