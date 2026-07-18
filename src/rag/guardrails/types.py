"""Result dataclasses shared across the guardrail pipeline's stages.

`GuardrailResponse` is deliberately shaped so Stage 3's future SQLite
`guardrail_verdicts` row can be built directly from `to_log_dict()` without
redesigning this module -- keeping the rich `list[NodeWithScore]` around for
today's callers (app_dev.py, tests, notebooks) while giving Stage 3 a flat,
JSON-serializable view whenever it's ready for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from llama_index.core.schema import NodeWithScore


class GuardrailAction(str, Enum):
    ANSWERED = "answered"
    REFUSED_LOW_CONFIDENCE = "refused_low_confidence"
    REFUSED_LOW_FAITHFULNESS = "refused_low_faithfulness"


@dataclass
class ConfidenceGateVerdict:
    passed: bool
    top_score: float | None
    threshold: float
    num_nodes_retrieved: int


@dataclass
class FaithfulnessVerdict:
    passed: bool
    score: float
    threshold: float
    model_name: str


@dataclass
class GuardrailResponse:
    query: str
    action: GuardrailAction
    answer: str
    source_nodes: list[NodeWithScore]
    gate_verdict: ConfidenceGateVerdict
    # Empty if the gate refused (no generation attempt was made); one entry
    # per generation attempt otherwise (index 0 = first pass, index 1 = the
    # single regeneration attempt, if it happened).
    faithfulness_verdicts: list[FaithfulnessVerdict]
    num_generation_attempts: int
    latency_ms: dict[str, float]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_log_dict(self) -> dict[str, Any]:
        """Flat, JSON/SQLite-friendly view of this response."""
        return {
            "query": self.query,
            "action": self.action.value,
            "answer": self.answer,
            "gate_passed": self.gate_verdict.passed,
            "gate_top_score": self.gate_verdict.top_score,
            "gate_threshold": self.gate_verdict.threshold,
            "faithfulness_scores": [v.score for v in self.faithfulness_verdicts],
            "faithfulness_passed_final": (
                self.faithfulness_verdicts[-1].passed if self.faithfulness_verdicts else None
            ),
            "num_generation_attempts": self.num_generation_attempts,
            "source_node_ids": [n.node.node_id for n in self.source_nodes],
            "latency_ms": self.latency_ms,
            "created_at": self.created_at,
        }
