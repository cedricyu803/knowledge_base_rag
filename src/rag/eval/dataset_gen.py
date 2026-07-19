"""LLM-assisted generation of a labelled QA eval set from indexed nodes.

Bootstraps `data/eval/qa_dataset.jsonl` by sampling nodes and asking the
configured LLM to write one question answerable *only* from that node's
text, plus a short reference answer (covers `CorrectnessEvaluator`'s need
for a gold answer without a second LLM call per node). Each row records
which node it came from (`relevant_node_ids`), which is what
`eval.retrieval_metrics` needs to score retrieval, and what
`eval.generation_metrics` needs for correctness/RAGAS scoring.

Per PLAN.md, auto-generated pairs alone aren't a trustworthy gold set --
`qa_dataset.jsonl` is plain jsonl (one row per line) specifically so a
human can open it and delete/edit individual lines to hand-curate a
trusted subset, the same way you'd trim any other flat text file.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import sleep

from llama_index.core.llms import LLM
from llama_index.core.schema import BaseNode

from rag.config import Settings, configure_llamaindex_settings, settings
from rag.ingestion.pipeline import get_or_build_index
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)

# Picture nodes are just captions (often terse -- see STAGE1_NOTES.md) and
# make weak grounding for a question; text/heading/table nodes have enough
# content to ask something specific and checkable.
SAMPLEABLE_ELEMENT_TYPES = {"text", "heading", "table"}

QA_GEN_PROMPT = """You are writing an evaluation question for a retrieval system.

Read the context below (from "{source_file}", page {page_number}) and write
ONE question that can be answered using ONLY this context, plus a short
answer to that question drawn only from the context.

Respond with strict JSON and nothing else, in this exact form:
{{"question": "...", "answer": "..."}}

Context:
---------------------
{context}
---------------------
"""


@dataclass
class QAItem:
    query: str
    gold_answer: str
    relevant_node_ids: list[str] = field(default_factory=list)
    source_file: str | None = None
    page_number: int | None = None
    element_type: str | None = None


def sample_nodes_for_eval(nodes: list[BaseNode], sample_size: int, seed: int) -> list[BaseNode]:
    """Seeded sample of text/heading/table nodes (reproducible across runs)."""
    candidates = [n for n in nodes if n.metadata.get("element_type") in SAMPLEABLE_ELEMENT_TYPES]
    if sample_size >= len(candidates):
        return candidates
    rng = random.Random(seed)  # nosec B311 - reproducible sampling, not security-sensitive
    return rng.sample(candidates, sample_size)


def _parse_qa_response(raw: str) -> tuple[str, str]:
    text = raw.strip()
    # Models sometimes wrap JSON in a markdown fence despite instructions.
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    data = json.loads(text)
    return data["question"], data["answer"]


def generate_qa_pairs(nodes: list[BaseNode], llm: LLM) -> list[QAItem]:
    """One LLM call per node -> (question, gold_answer). Skips nodes whose
    response isn't parseable JSON rather than failing the whole batch (same
    per-item resilience pattern as `parser.parse_knowledge_base`).
    """
    items: list[QAItem] = []
    for node in nodes:
        sleep(5)  # avoid rate-limiting / overloading the LLM
        prompt = QA_GEN_PROMPT.format(
            source_file=node.metadata.get("source_file"),
            page_number=node.metadata.get("page_number"),
            context=node.get_content(),
        )
        try:
            response = llm.complete(prompt)
            question, answer = _parse_qa_response(response.text)
        except Exception as e:
            logger.warning(f"Skipping node {node.node_id}: QA generation/parsing failed: {e}")
            continue

        items.append(
            QAItem(
                query=question,
                gold_answer=answer,
                relevant_node_ids=[node.node_id],
                source_file=node.metadata.get("source_file"),
                page_number=node.metadata.get("page_number"),
                element_type=node.metadata.get("element_type"),
            )
        )
    return items


def save_qa_dataset(items: list[QAItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    logger.info(f"Wrote {len(items)} QA rows to {path}")


def load_qa_dataset(path: Path) -> list[QAItem]:
    items: list[QAItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(QAItem(**json.loads(line)))
    return items


def generate_and_save_qa_dataset(s: Settings = settings) -> list[QAItem]:
    configure_llamaindex_settings(s)
    _, nodes = get_or_build_index(s)
    sampled = sample_nodes_for_eval(nodes, s.eval_sample_size, s.eval_seed)
    logger.info(f"Sampled {len(sampled)} nodes for QA generation (of {len(nodes)} total)")

    from llama_index.core import Settings as LISettings

    items = generate_qa_pairs(sampled, LISettings.llm)
    save_qa_dataset(items, s.eval_dataset_path)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Stage 2 labelled QA eval set.")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    s = settings.model_copy(
        update={
            k: v
            for k, v in {
                "eval_sample_size": args.sample_size,
                "eval_seed": args.seed,
                "eval_dataset_path": args.output,
            }.items()
            if v is not None
        }
    )
    generate_and_save_qa_dataset(s)


if __name__ == "__main__":
    main()
