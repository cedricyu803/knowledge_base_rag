"""Sweeps RAG configs across the labelled QA set and writes a comparison
table -- the actual evidence of tuning PLAN.md asks Stage 2 to produce,
rather than a single number.

Two separate sweeps, kept apart deliberately for cost reasons (generation
metrics mean real LLM calls per query per config):

- **Retrieval sweep** (always runs, no LLM calls): full grid of
  `top_k` x `hybrid_alpha` x `rerank_enabled` -- everything that changes
  which nodes get retrieved/ranked. `response_mode` doesn't affect
  retrieval, so it's excluded here.
- **Generation sweep** (`--include-generation`, opt-in): `rerank_enabled` x
  `response_mode`, at the retrieval sweep's default `top_k`/`hybrid_alpha`
  (Settings' defaults) rather than the full retrieval grid -- crossing
  every retrieval config with every generation config would multiply LLM
  calls far past what's reasonable for a Gemini API budget.

`chunk_size`/`chunk_overlap` are held fixed at `Settings` defaults in both
sweeps above (varying them means a full Docling re-parse per value,
expensive) -- pass `--sweep-chunking` to additionally sweep chunk_size
against a fresh, unpersisted index per value.
"""

from __future__ import annotations

import argparse
import itertools
import json
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from tqdm import tqdm

from rag.config import (ResponseMode, Settings, configure_llamaindex_settings,
                        configure_reranker, settings)
from rag.eval.dataset_gen import QAItem, load_qa_dataset
from rag.eval.generation_metrics import (evaluate_correctness,
                                         evaluate_faithfulness_relevancy,
                                         evaluate_ragas)
from rag.eval.retrieval_metrics import \
    evaluate_retriever_llamaindex  # evaluate_retriever,
from rag.ingestion.pipeline import build_index, get_or_build_index
from rag.query_engine import build_query_engine
from rag.retrieval.hybrid import build_hybrid_retriever
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)

RETRIEVAL_GRID: dict[str, list[Any]] = {
    "top_k": [3, 5, 10],
    "hybrid_alpha": [0.0, 0.5, 1.0],
    # "rerank_enabled": [False, True],
    "rerank_enabled": [False],
}
GENERATION_GRID: dict[str, list[Any]] = {
    # "rerank_enabled": [False, True],
    "rerank_enabled": [False],
    # Enum members, not raw strings: `Settings.model_copy(update=...)` sets
    # fields directly without pydantic's usual validation/coercion, so a
    # plain string here would reach `build_synthesizer` as a `str` instead
    # of `ResponseMode`, and `response_mode.value` would raise.
    "response_mode": [ResponseMode.COMPACT, ResponseMode.REFINE],
}
CHUNKING_GRID: dict[str, list[Any]] = {
    "chunk_size": [256, 512, 1024],
}


def _grid_configs(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def _plain(overrides: dict[str, Any]) -> dict[str, Any]:
    # `ResponseMode` is a `(str, Enum)` mix-in whose default `__str__`
    # returns "ResponseMode.COMPACT", not the bare value -- unwrap via
    # `.value` so config ids/filenames/CSV columns read "compact", not that
    # qualified form.
    return {k: (v.value if isinstance(v, Enum) else v) for k, v in overrides.items()}


def _config_id(overrides: dict[str, Any]) -> str:
    return "_".join(f"{k}={v}" for k, v in sorted(_plain(overrides).items()))


def _build_scored_retriever(
    index: VectorStoreIndex, nodes: list[BaseNode], cfg: Settings
) -> BaseRetriever:
    """Retriever reflecting cfg's top_k/hybrid_alpha/rerank_enabled.

    Deliberately bypasses `build_query_engine` here: that also configures
    `Settings.llm`, and `GoogleGenAI` validates the API key with a live
    call on construction (see STAGE1_NOTES.md #6) -- unnecessary cost when
    only retrieval is being scored. `Settings.llm` is configured once,
    up front, by the caller instead (`force_reconfigure=False` below is a
    no-op once that's done).
    """
    base_retriever = build_hybrid_retriever(
        index=index,
        nodes=nodes,
        similarity_top_k=cfg.top_k,
        hybrid_alpha=cfg.hybrid_alpha,
        settings=cfg,
        force_reconfigure=False,
    )
    if not cfg.rerank_enabled:
        return base_retriever

    configure_reranker(cfg, force_reconfigure=False)
    from llama_index.core import Settings as LISettings

    reranker = LISettings.reranker

    class _RerankedRetriever(BaseRetriever):
        def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
            candidates = base_retriever.retrieve(query_bundle)
            return reranker.postprocess_nodes(candidates, query_bundle=query_bundle)

    return _RerankedRetriever()


def _write_result(results_dir: Path, name: str, row: dict[str, Any]) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{name}.json").write_text(json.dumps(row, indent=2, default=str))


def run_retrieval_sweep(
    index: VectorStoreIndex,
    nodes: list[BaseNode],
    qa_dataset: list[QAItem],
    s: Settings,
    results_dir: Path,
    prefix: str = "retrieval",
) -> list[dict[str, Any]]:
    rows = []
    for overrides in tqdm(_grid_configs(RETRIEVAL_GRID)):
        cfg = s.model_copy(update=overrides)
        config_id = _config_id(overrides)
        logger.info(f"[{prefix}] {config_id}")

        retriever = _build_scored_retriever(index, nodes, cfg)
        # hand = evaluate_retriever(retriever, qa_dataset)
        metrics = evaluate_retriever_llamaindex(retriever, qa_dataset)

        row: dict[str, Any] = {"config_id": config_id, **_plain(overrides)}
        # row.update({f"hand_{k}": v for k, v in hand.aggregate.items()})
        # row.update({f"llamaindex_{k}": v for k, v in cross_check.aggregate.items()})
        row.update({k: v for k, v in metrics.aggregate.items()})
        rows.append(row)
        _write_result(results_dir, f"{prefix}_{config_id}", row)
    return rows


def run_generation_sweep(
    index: VectorStoreIndex,
    nodes: list[BaseNode],
    qa_dataset: list[QAItem],
    s: Settings,
    results_dir: Path,
    include_ragas: bool,
    prefix: str = "generation",
) -> list[dict[str, Any]]:
    rows = []
    for overrides in tqdm(_grid_configs(GENERATION_GRID)):
        cfg = s.model_copy(update=overrides)
        config_id = _config_id(overrides)
        logger.info(f"[{prefix}] {config_id}")

        query_engine = build_query_engine(index, nodes, cfg, force_reconfigure=False)
        fr = evaluate_faithfulness_relevancy(query_engine, qa_dataset)
        correctness = evaluate_correctness(query_engine, qa_dataset)

        row: dict[str, Any] = {"config_id": config_id, **_plain(overrides)}
        row.update(fr.aggregate)
        row.update(correctness.aggregate)

        if include_ragas:
            ragas_summary = evaluate_ragas(query_engine, qa_dataset)
            row.update({f"ragas_{k}": v for k, v in ragas_summary.aggregate.items()})

        rows.append(row)
        _write_result(results_dir, f"{prefix}_{config_id}", row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep RAG configs and compare retrieval/generation metrics."
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--include-generation", action="store_true")
    parser.add_argument("--include-ragas", action="store_true")
    parser.add_argument(
        "--sweep-chunking",
        action="store_true",
        help="Also sweep chunk_size (slow: re-parses the knowledge base per value).",
    )
    args = parser.parse_args()

    s = settings
    dataset_path = args.dataset_path or s.eval_dataset_path
    qa_dataset = load_qa_dataset(dataset_path)
    # qa_dataset = qa_dataset[:3]
    logger.info(f"Loaded {len(qa_dataset)} QA rows from {dataset_path}")

    configure_llamaindex_settings(s)
    index, nodes = get_or_build_index(s)

    retrieval_rows = run_retrieval_sweep(index, nodes, qa_dataset, s, s.eval_results_dir)
    retrieval_df = pd.DataFrame(retrieval_rows)
    retrieval_df.to_csv(s.eval_results_dir / "retrieval_comparison.csv", index=False)
    logger.info("\n=== Retrieval sweep complete ===")

    if args.include_generation:
        generation_rows = run_generation_sweep(
            index, nodes, qa_dataset, s, s.eval_results_dir, args.include_ragas
        )
        generation_df = pd.DataFrame(generation_rows).sort_values("faithfulness", ascending=False)
        generation_df.to_csv(s.eval_results_dir / "generation_comparison.csv", index=False)
        logger.info("\n=== Generation sweep complete===")

    if args.sweep_chunking:
        logger.warning("--sweep-chunking: re-parsing the knowledge base per chunk_size value")
        for overrides in _grid_configs(CHUNKING_GRID):
            chunk_cfg = s.model_copy(update=overrides)
            config_id = _config_id(overrides)
            logger.info(f"[chunking] {config_id}: building an unpersisted index...")
            chunk_index, chunk_nodes = build_index(chunk_cfg, persist=False)

            prefix = f"chunking_{config_id}_retrieval"
            rows = run_retrieval_sweep(
                chunk_index, chunk_nodes, qa_dataset, chunk_cfg, s.eval_results_dir, prefix=prefix
            )
            df = pd.DataFrame(rows)
            df.to_csv(s.eval_results_dir / f"{prefix}_comparison.csv", index=False)
            logger.info(f"\n=== Chunking sweep: {config_id} ===")


if __name__ == "__main__":
    main()
