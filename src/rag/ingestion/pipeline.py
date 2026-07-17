"""End-to-end ingestion: load PDFs -> parse (layout-aware) -> chunk -> embed
-> persist.

`get_or_build_index` is the one function everything else (dev app, notebooks,
benchmark runner) should call: it rebuilds from the PDFs only if no
persisted index exists yet, otherwise it loads the cached one. Delete
`data/storage/` to force a full re-parse (e.g. after changing chunk_size,
which requires re-chunking, not just re-embedding).
"""

from __future__ import annotations

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import BaseNode

from rag.config import Settings, configure_embeddings, settings
from rag.ingestion.chunking import build_nodes
from rag.ingestion.parser import parse_knowledge_base


def build_index(
    s: Settings = settings, persist: bool = True
) -> tuple[VectorStoreIndex, list[BaseNode]]:
    configure_embeddings(s)

    elements = parse_knowledge_base(s.knowledge_base_dir)
    nodes = build_nodes(elements, chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)

    index = VectorStoreIndex(nodes)

    if persist:
        s.storage_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(s.storage_dir))

    return index, nodes


def load_index(s: Settings = settings) -> tuple[VectorStoreIndex, list[BaseNode]]:
    """Load a previously persisted index. Nodes are read back out of the
    index's docstore rather than re-parsed, so the BM25 retriever (which
    needs the raw node list, not just the vector index) sees the same set.
    """
    configure_embeddings(s)

    storage_context = StorageContext.from_defaults(persist_dir=str(s.storage_dir))
    index = load_index_from_storage(storage_context)
    nodes = list(index.docstore.docs.values())
    return index, nodes


def get_or_build_index(s: Settings = settings) -> tuple[VectorStoreIndex, list[BaseNode]]:
    if (s.storage_dir / "docstore.json").exists():
        return load_index(s)
    return build_index(s, persist=True)
