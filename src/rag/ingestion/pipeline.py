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
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)


def build_index(
    s: Settings = settings, persist: bool = True
) -> tuple[VectorStoreIndex, list[BaseNode]]:
    logger.debug("Configuring embeddings and chunking settings...")
    configure_embeddings(s)

    logger.debug(f"Parsing knowledge base from {s.knowledge_base_dir}...")
    elements = parse_knowledge_base(s.knowledge_base_dir)
    nodes = build_nodes(elements, chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)

    logger.debug(f"Building index with {len(nodes)} nodes...")
    index = VectorStoreIndex(nodes)

    if persist:
        logger.info(f"Persisting index to {s.storage_dir}...")
        s.storage_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(s.storage_dir))

    return index, nodes


def load_index(s: Settings = settings) -> tuple[VectorStoreIndex, list[BaseNode]]:
    """Load a previously persisted index. Nodes are read back out of the
    index's docstore rather than re-parsed, so the BM25 retriever (which
    needs the raw node list, not just the vector index) sees the same set.
    """
    logger.debug(f"Loading index from {s.storage_dir}...")
    configure_embeddings(s)

    logger.debug("Loading index from storage...")
    storage_context = StorageContext.from_defaults(persist_dir=str(s.storage_dir))
    index = load_index_from_storage(storage_context)
    nodes = list(index.docstore.docs.values())
    logger.debug(f"Loaded {len(nodes)} nodes from index docstore.")
    return index, nodes


def get_or_build_index(s: Settings = settings) -> tuple[VectorStoreIndex, list[BaseNode]]:
    if (s.storage_dir / "docstore.json").exists():
        logger.debug("Found existing index; loading from storage...")
        return load_index(s)
    logger.info("No existing index found; building a new one...")
    return build_index(s, persist=True)
