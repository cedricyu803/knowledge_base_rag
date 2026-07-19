"""A small, hand-written set of out-of-domain/unanswerable queries for
calibrating Stage 2b's confidence gate.

`eval/dataset_gen.py`'s `qa_dataset.jsonl` is LLM-generated *from* indexed
nodes, so by construction every row is answerable -- it can calibrate "is
this retrieval good enough to answer" but has no examples of "this should
be refused" to calibrate against. Hand-writing this set (rather than
LLM-generating it, the way `qa_dataset.jsonl` was bootstrapped) is
deliberate: the whole point is queries an LLM sampling only in-domain nodes
structurally can't produce.

The knowledge base here is Roger Hargrave's articles on historical violin
making (Stradivari/Guarneri/Stainer, arching, purfling, mould construction,
labels, bass bars). Two flavours of "should refuse" are covered:
- clearly off-domain (cooking, astronomy, sport, software, ...) -- the
  retriever should find nothing relevant at all.
- near-domain but not covered by this specific knowledge base (electric
  guitars, modern CNC violin manufacturing, cello bow-hair sourcing, ...)
  -- a harder case: semantically adjacent enough that a weak retriever
  might still surface *something*, but nothing that actually answers it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from rag.config import settings


@dataclass
class AdversarialItem:
    query: str
    reason: str  # why this is expected to be unanswerable from this knowledge base


OFF_DOMAIN_QUERIES: list[AdversarialItem] = [
    AdversarialItem(
        "What is the boiling point of water at sea level?", "unrelated domain: physics/chemistry"
    ),
    AdversarialItem(
        "How do I train a convolutional neural network for image classification?",
        "unrelated domain: machine learning",
    ),
    AdversarialItem(
        "What were the main causes of the French Revolution?", "unrelated domain: history"
    ),
    AdversarialItem("How many moons does Jupiter have?", "unrelated domain: astronomy"),
    AdversarialItem(
        "What's a good recipe for a classic beef bourguignon?", "unrelated domain: cooking"
    ),
    AdversarialItem(
        "What are the offside rules in professional football?", "unrelated domain: sport"
    ),
    AdversarialItem(
        "How does compound interest work on a savings account?", "unrelated domain: finance"
    ),
    AdversarialItem(
        "What vitamins are important for bone health?", "unrelated domain: nutrition/medicine"
    ),
    AdversarialItem(
        "What is the time complexity of quicksort in the average case?",
        "unrelated domain: computer science",
    ),
    AdversarialItem("Who directed the movie Casablanca?", "unrelated domain: film/pop culture"),
]

NEAR_DOMAIN_QUERIES: list[AdversarialItem] = [
    AdversarialItem(
        "How do you set the intonation on an electric guitar?",
        "adjacent domain (fretted string instrument setup) but not violin making",
    ),
    AdversarialItem(
        "What CNC toolpaths are used in modern computer-controlled violin manufacturing?",
        "near-domain but this knowledge base covers historical hand craftsmanship, not CNC",
    ),
    AdversarialItem(
        "Where is horsehair for cello and viola bows typically sourced from today?",
        "adjacent topic (bow making) not covered by this knowledge base",
    ),
    AdversarialItem(
        "What synthetic alternatives to gut strings are used on modern violins?",
        "adjacent topic (modern strings) not covered by this historical knowledge base",
    ),
    AdversarialItem(
        "How do luthiers repair a cracked guitar soundboard?",
        "adjacent instrument (guitar) and topic (repair) not covered here",
    ),
    AdversarialItem(
        "What humidity and temperature controls are recommended in a modern violin "
        "storage facility?",
        "adjacent topic (instrument storage/conservation) not covered here",
    ),
    AdversarialItem(
        "What is the going auction price for a certified Stradivari violin today?",
        "adjacent topic (market/valuation) not covered by this making-technique knowledge base",
    ),
    AdversarialItem(
        "How do modern violin makers use 3D scanning to reproduce a historical instrument's "
        "exact dimensions?",
        "near-domain but this knowledge base predates/doesn't cover 3D scanning workflows",
    ),
]

ADVERSARIAL_ITEMS: list[AdversarialItem] = OFF_DOMAIN_QUERIES + NEAR_DOMAIN_QUERIES


def save_adversarial_dataset(items: list[AdversarialItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def load_adversarial_dataset(path: Path) -> list[AdversarialItem]:
    items: list[AdversarialItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(AdversarialItem(**json.loads(line)))
    return items


def main() -> None:
    """Writes the hand-written set above to `Settings.eval_dataset_path`'s
    sibling `adversarial_queries.jsonl`. There's nothing to "generate" here
    (no LLM call, no index needed) -- this just persists the constant above
    so notebooks/scripts load it the same way `qa_dataset.jsonl` is loaded.
    """

    output_path = settings.eval_dataset_path.with_name("adversarial_queries.jsonl")
    save_adversarial_dataset(ADVERSARIAL_ITEMS, output_path)
    print(f"Wrote {len(ADVERSARIAL_ITEMS)} adversarial queries to {output_path}")


if __name__ == "__main__":
    main()
