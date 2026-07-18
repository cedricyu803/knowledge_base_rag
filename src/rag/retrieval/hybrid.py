"""Hybrid retrieval: a dense (embedding) retriever fused with a sparse (BM25)
retriever.

Why hybrid at all: dense embeddings are good at conceptual/semantic matches
("how do you graduate the thickness of a plate") but can miss queries that
hinge on an exact keyword or code the embedding model has never seen
("Stainer 1679" or a specific measurement). BM25 is the opposite: exact
term overlap, no semantic generalisation. Fusing both covers more query
shapes than either alone, which is the whole justification for the "hybrid
search" requirement in Stage 1.

The sparse side is a hand-rolled BM25 retriever (via `rank_bm25`) rather
than a packaged LlamaIndex BM25 integration, so the tokenisation and
scoring are fully visible instead of hidden behind another dependency.
"""

from __future__ import annotations

import re

from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from rank_bm25 import BM25Okapi

from rag.config import Settings, configure_retrieval_settings, settings
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)
_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever(BaseRetriever):
    """Minimal BM25 sparse retriever over an explicit list of nodes.

    Built directly on `rank_bm25.BM25Okapi` rather than a packaged
    integration so the two moving parts — tokenisation and scoring — are
    plain Python you can step through.

    similarity_top_k is the number of top-scoring nodes to return,
    which is the same as the `top_k` parameter in the Settings dataclass.
    The BM25 retriever is used in the hybrid retrieval process,
    where it is fused with a dense retriever to provide a more
    comprehensive retrieval mechanism that captures both semantic
    and exact keyword matches.
    The `similarity_top_k` parameter allows users to control how many of the
    highest-scoring nodes are returned from the BM25 retriever,
    which can be useful for tuning the retrieval process based on
    the specific needs of the application.
    """

    def __init__(self, nodes: list[TextNode], similarity_top_k: int = 5):
        self._nodes = nodes
        self._similarity_top_k = similarity_top_k
        corpus = [_tokenize(n.get_content()) for n in nodes]
        self._bm25 = BM25Okapi(corpus)
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        scores = self._bm25.get_scores(_tokenize(query_bundle.query_str))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top = ranked[: self._similarity_top_k]
        return [NodeWithScore(node=self._nodes[i], score=float(scores[i])) for i in top]


def build_hybrid_retriever(
    index: VectorStoreIndex,
    nodes: list[TextNode],
    similarity_top_k: int = 5,
    hybrid_alpha: float = 0.5,
    settings: Settings = settings,
    force_reconfigure: bool = False,
) -> QueryFusionRetriever:
    """Fuse a dense retriever (over `index`) with the BM25 retriever above.

    NOTE: similarity_top_k and hybrid_alpha do not
    pass through to the underlying retrievers; no need to reconfigure
    if changed.

    `hybrid_alpha` is the weight on the dense retriever; the sparse
    retriever gets `(1 - hybrid_alpha)`. `mode="relative_score"` normalises
    each retriever's scores to [0, 1] before combining by weight, which is
    more interpretable when tuning alpha than reciprocal-rank fusion.
    `num_queries=1` disables LLM-based query rewriting/expansion — we want
    a plain fusion of the two retrievers, not an extra LLM call per query.

    Args:
        index (VectorStoreIndex): The dense vector store index to retrieve from.
        nodes (list[TextNode]): The list of text nodes to retrieve from using BM25.
        similarity_top_k (int): The number of top-scoring nodes to return from each retriever.
        hybrid_alpha (float): The weight on the dense retriever; the sparse retriever gets (1 - hybrid_alpha).
        settings (Settings): The settings object containing configuration parameters.
        force_reconfigure (bool): Whether to force reconfiguration of the retrieval settings.
    Returns:
        QueryFusionRetriever: A retriever that fuses the dense and sparse retrievers.
    """
    configure_retrieval_settings(settings, force_reconfigure=force_reconfigure)
    dense_retriever = index.as_retriever(similarity_top_k=similarity_top_k)
    sparse_retriever = BM25Retriever(nodes=nodes, similarity_top_k=similarity_top_k)

    return QueryFusionRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        retriever_weights=[hybrid_alpha, 1.0 - hybrid_alpha],
        similarity_top_k=similarity_top_k,
        num_queries=1,
        mode="relative_score",
        use_async=False,
    )


class RetrieverWithRerank(BaseRetriever):
    # Wraps a retriever and a reranker into a single retriever that first retrieves
    # used with llamaindex RetrieverEvaluator
    def __init__(self, retriever, reranker):
        self._retriever = retriever
        self._reranker = reranker
        super().__init__()

    def _retrieve(self, query_bundle):
        # 1. Retrieve initial set of nodes
        nodes = self._retriever.retrieve(query_bundle)
        # 2. Rerank the retrieved nodes
        reranked_nodes = self._reranker.postprocess_nodes(nodes, query_bundle)
        return reranked_nodes
