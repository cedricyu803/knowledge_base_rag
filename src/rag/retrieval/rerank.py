"""Optional cross-encoder reranker, applied as a node postprocessor after
hybrid retrieval.

Why it's separate from retrieval: a bi-encoder (the embedding model) scores
query and document independently, which is fast but coarse. A cross-encoder
reranker scores the (query, document) pair jointly, which is slower but
more accurate — so the usual pattern is "retrieve wide with the cheap
retriever, then rerank narrow with the expensive one". Toggling this
on/off is one of the axes swept in Stage 2's benchmark.
"""

from __future__ import annotations

from llama_index.core.postprocessor import SentenceTransformerRerank


def build_reranker(
    model: str = "BAAI/bge-reranker-base", top_n: int = 3
) -> SentenceTransformerRerank:
    return SentenceTransformerRerank(model=model, top_n=top_n)
