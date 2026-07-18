"""Wires retriever + optional reranker + synthesizer into one query engine.

This is the single assembly point Stage 1's dev app and Stage 2's benchmark
runner both call, so tuning a parameter always means "change `Settings` /
pass different kwargs here", never "edit the pipeline in two places".
"""

from __future__ import annotations

from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import TextNode

from rag.config import Settings, settings
from rag.generation.synthesizer import build_synthesizer
from rag.retrieval.hybrid import build_hybrid_retriever


def build_query_engine(
    index: VectorStoreIndex,
    nodes: list[TextNode],
    s: Settings = settings,
    force_reconfigure: bool = False,
) -> RetrieverQueryEngine:

    # also configures the reranker if s.rerank_enabled
    retriever = build_hybrid_retriever(
        index=index,
        nodes=nodes,
        settings=s,
        similarity_top_k=s.top_k,
        hybrid_alpha=s.hybrid_alpha,
        force_reconfigure=force_reconfigure,
    )

    node_postprocessors = []
    if s.rerank_enabled:
        # configure_reranker is called inside build_hybrid_retriever
        # as part of configure_retrieval_settings
        # configure_reranker(s, force_reconfigure=force_reconfigure)
        from llama_index.core import Settings as LISettings

        node_postprocessors.append(LISettings.reranker)

    synthesizer = build_synthesizer(response_mode=s.response_mode)

    return RetrieverQueryEngine(
        retriever=retriever,
        node_postprocessors=node_postprocessors,
        response_synthesizer=synthesizer,
    )
