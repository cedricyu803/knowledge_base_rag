"""Single source of truth for every tunable in the RAG pipeline.

Every other module reads parameters from a `Settings` instance rather than
hard-coding values, so Stage 2's benchmark sweeps can vary any of these
fields (chunk_size, top_k, hybrid_alpha, ...) without touching pipeline code.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)


class LLMProvider(str, Enum):
    GEMINI = "gemini"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class ResponseMode(str, Enum):
    COMPACT = "compact"
    REFINE = "refine"
    TREE_SUMMARIZE = "tree_summarize"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM ---
    llm_provider: LLMProvider = LLMProvider.GEMINI
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.1-flash-lite"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5"

    # --- Embeddings (always local/open-source) ---
    hf_hub_offline: bool = (
        False  # stay offline after downloading the model once, to avoid repeated downloads
    )
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_folder: str | None = None

    # --- Paths ---
    knowledge_base_dir: Path = Path("knowledge_base")
    storage_dir: Path = Path("data/storage")

    # --- Eval (Stage 2) ---
    eval_dataset_path: Path = Path("data/eval/qa_dataset.jsonl")
    eval_results_dir: Path = Path("data/eval/results")
    eval_sample_size: int = 30  # nodes sampled for LLM-generated QA pairs
    eval_seed: int = 42  # reproducible node sampling
    # Delay between successive LLM calls in eval/generation_metrics.py's
    # per-query loops (query + judge calls add up fast across a QA
    # dataset/config sweep and can trip the Gemini free tier's per-minute
    # rate limit, "429 RESOURCE_EXHAUSTED"). 0 disables throttling.
    eval_llm_request_delay_seconds: float = 3.0

    # --- Chunking ---
    chunk_size: int = 512
    chunk_overlap: int = 50

    # --- Retrieval ---
    top_k: int = 5
    hybrid_alpha: float = Field(
        0.5, ge=0.0, le=1.0, description="Weight on the dense retriever; sparse gets (1 - alpha)."
    )
    rerank_enabled: bool = False
    rerank_top_n: int = 3
    rerank_model: str = "BAAI/bge-reranker-base"

    # --- Generation ---
    # response_mode: COMPACT or REFINE or TREE_SUMMARIZE
    # COMPACT: stuffs as many retrieved chunks as fit into a single prompt and asks the LLM once.
    # REFINE: starts an answer from the first chunk, then walks through the rest one at a time asking the LLM to revise its answer with each new chunk.
    # TREE_SUMMARIZE: recursively summarises chunks pairwise/bottom-up into a final answer.
    response_mode: ResponseMode = ResponseMode.COMPACT
    logger.debug(
        f"Settings loaded: {model_config=}, {llm_provider=}, {knowledge_base_dir=}, {storage_dir=}, {chunk_size=}, {top_k=}, {hybrid_alpha=}, {response_mode=}"
    )


settings = Settings()


def build_llm(s: Settings = settings):
    """Construct the LlamaIndex LLM object for whichever provider is selected.

    Imports are local to each branch so that, e.g., picking OPENAI doesn't
    require llama-index-llms-anthropic to be installed.
    """
    logger.debug(f"Building LLM for provider {s.llm_provider}...")
    if s.llm_provider == LLMProvider.GEMINI:
        from llama_index.llms.google_genai import GoogleGenAI

        return GoogleGenAI(model=s.gemini_model, api_key=s.gemini_api_key)
    if s.llm_provider == LLMProvider.OPENAI:
        from llama_index.llms.openai import OpenAI

        return OpenAI(model=s.openai_model, api_key=s.openai_api_key)
    if s.llm_provider == LLMProvider.ANTHROPIC:
        from llama_index.llms.anthropic import Anthropic

        return Anthropic(model=s.anthropic_model, api_key=s.anthropic_api_key)
    raise ValueError(f"Unknown LLM provider: {s.llm_provider}")


def configure_llm(s: Settings = settings, force_reconfigure: bool = False) -> None:
    """Wire llama_index.core.Settings.llm."""
    logger.debug("Configuring LLM settings...")
    from llama_index.core import Settings as LISettings

    if LISettings._llm is not None and not force_reconfigure:
        logger.debug("LLM already configured; skipping reconfiguration.")
        return
    else:
        logger.info("force_reconfigure is enabled or LLM is not configured; configuring LLM...")
        LISettings.llm = build_llm(s)


def build_embed_model(s: Settings = settings):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    logger.debug(f"Building embedding model for provider {s.embedding_model}...")
    if s.hf_hub_offline and s.embedding_cache_folder:
        logger.debug(f"Using offline cache folder for embeddings: {s.embedding_cache_folder}")
        return HuggingFaceEmbedding(
            model_name=s.embedding_model, cache_folder=s.embedding_cache_folder
        )
    else:
        return HuggingFaceEmbedding(model_name=s.embedding_model)


def configure_embeddings(s: Settings = settings, force_reconfigure: bool = False) -> None:
    """Wire llama_index.core.Settings.embed_model (+ chunk defaults) only.

    Ingestion (parse/chunk/embed/persist) never calls the LLM, so it should
    never need a valid LLM API key to run. Call this before building or
    loading an index.
    """
    logger.debug("Configuring embeddings and chunking settings...")
    from llama_index.core import Settings as LISettings

    if LISettings._embed_model is not None and not force_reconfigure:
        logger.debug("Embedding model already configured; skipping reconfiguration.")
        return

    logger.info(
        "force_reconfigure is enabled or embedding model is not configured; "
        "configuring embedding model and chunking settings..."
    )
    LISettings.embed_model = build_embed_model(s)
    LISettings.chunk_size = s.chunk_size
    LISettings.chunk_overlap = s.chunk_overlap


def build_reranker(s: Settings = settings):
    from llama_index.core.postprocessor import SentenceTransformerRerank

    reranker = SentenceTransformerRerank(model=s.rerank_model, top_n=s.rerank_top_n)
    return reranker


def configure_reranker(s: Settings = settings, force_reconfigure: bool = False) -> None:
    """Wire llama_index.core.Settings.reranker."""
    logger.debug("Configuring reranker settings...")
    from llama_index.core import Settings as LISettings

    if (
        "reranker" in LISettings.__dir__()
        and LISettings.reranker is not None
        and not force_reconfigure
    ):
        logger.debug("Reranker already configured; skipping reconfiguration.")
        return

    logger.info(
        "force_reconfigure is enabled or reranker is not configured; configuring reranker..."
    )
    LISettings.reranker = build_reranker(s)


def configure_retrieval_settings(s: Settings = settings, force_reconfigure: bool = False) -> None:
    """Wire llama_index.core.Settings.llm AND .reranker from our config."""
    logger.debug("Configuring Llamaindex settings...")

    configure_llm(s, force_reconfigure=force_reconfigure)
    if s.rerank_enabled:
        configure_reranker(s, force_reconfigure=force_reconfigure)


def configure_llamaindex_settings(s: Settings = settings, force_reconfigure: bool = False) -> None:
    """Wire llama_index.core.Settings.llm AND .embed_model from our config.

    Call this once at the start of any script/notebook/app that will
    actually *query* (not just ingest) — response synthesis needs
    `Settings.llm`, which `configure_embeddings` deliberately leaves unset.
    """
    logger.debug("Configuring Llamaindex settings...")

    # configure_embeddings is for indexing only
    configure_embeddings(s, force_reconfigure=force_reconfigure)
    # llm and reranker are required for retrieval
    # llm is required for generation
    configure_llm(s, force_reconfigure=force_reconfigure)
    if s.rerank_enabled:
        configure_reranker(s, force_reconfigure=force_reconfigure)
