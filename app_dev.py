"""Stage 1 dev interface: live-tune ingestion/retrieval/generation parameters
and immediately see retrieved nodes + the final answer side by side.

Run with: streamlit run app_dev.py

Changing chunk_size/chunk_overlap re-parses and re-embeds the knowledge
base (slow, cached via st.cache_resource per unique pair). Changing
top_k/hybrid_alpha/rerank/response_mode only rebuilds the query engine
(fast) since the underlying index doesn't change.
"""

from __future__ import annotations

import streamlit as st

from rag.config import ResponseMode, Settings, settings
from rag.ingestion.pipeline import get_or_build_index
from rag.query_engine import build_query_engine
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)

st.set_page_config(page_title="RAG Dev Tuner", layout="wide")
st.title("RAG Dev Tuner")

with st.sidebar:
    # st.header("Ingestion")
    # chunk_size = st.slider("chunk_size", 128, 1024, 512, step=64)
    # chunk_overlap = st.slider("chunk_overlap", 0, 200, 50, step=10)

    st.header("Retrieval")
    top_k = st.slider("top_k", 1, 15, 5)
    hybrid_alpha = st.slider(
        "hybrid_alpha (dense weight; sparse gets 1 - alpha)", 0.0, 1.0, 0.5, step=0.05
    )
    rerank_enabled = st.checkbox("rerank_enabled", value=False)
    rerank_top_n = st.slider("rerank_top_n", 1, 10, 3, disabled=not rerank_enabled)

    st.header("Generation")
    response_mode = st.selectbox("response_mode", [m.value for m in ResponseMode], index=0)


# NOTE: skip tuning chunk_size/chunk_overlap for now since it is time consuming
@st.cache_resource(show_spinner="Loading knowledge base index...")
def get_index(_settings: Settings):
    return get_or_build_index(_settings)


index, nodes = get_index(settings)

s = Settings(
    top_k=top_k,
    hybrid_alpha=hybrid_alpha,
    rerank_enabled=rerank_enabled,
    rerank_top_n=rerank_top_n,
    response_mode=ResponseMode(response_mode),
)
query_engine = build_query_engine(index, nodes, s, force_reconfigure=True)

st.caption(f"{len(nodes)} nodes indexed from `{s.knowledge_base_dir}`")

query = st.text_input("Ask a question about the knowledge base")

if query:
    with st.spinner("Retrieving + generating..."):
        response = query_engine.query(query)

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Answer")
        st.write(str(response))

    with right:
        st.subheader(f"Retrieved nodes ({len(response.source_nodes)})")
        for i, node_with_score in enumerate(response.source_nodes, start=1):
            meta = node_with_score.node.metadata
            label = (
                f"[{i}] score={node_with_score.score:.4f} "
                f"— {meta.get('source_file')} p.{meta.get('page_number')} "
                f"({meta.get('element_type')})"
            )
            with st.expander(label):
                st.text(node_with_score.node.get_content())
