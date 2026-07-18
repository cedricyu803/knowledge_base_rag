"""Post-generation guardrail: score a generated answer against its retrieved
context with a small, local, free cross-encoder -- a cheap per-turn check
for the hot path, distinct from the heavier LLM-judge `FaithfulnessEvaluator`
used offline in Stage 2's benchmark sweeps (`eval/generation_metrics.py`).

Vectara's purpose-built `hallucination_evaluation_model` was the first
choice (per PLAN.md) but its custom `trust_remote_code` model class raises
`AttributeError: ... 'all_tied_weights_keys'` against the `transformers`
version installed in this project's venv -- a real environment
incompatibility, not a usage mistake (see STAGE2B_NOTES.md). The default
here is instead a standard NLI cross-encoder
(`cross-encoder/nli-deberta-v3-base`): scored as premise=context,
hypothesis=answer, faithfulness = P(entailment). `_score_from_output`
also handles a model that returns one scalar per pair directly (e.g. if a
single-score hallucination model like Vectara's is swapped back in once
the environment issue is resolved), so switching `faithfulness_model`
doesn't silently misinterpret the output shape.

`_strip_citations` matters more than it looks: `generation/prompts.py`'s
QA/refine templates *require* every claim to end with a `(source_file,
p.page_number)` citation (Stage 1's cite-or-refuse contract), but that
citation string is never literally present in the retrieved context, so an
NLI model scores it as unsupported regardless of how faithful the actual
claim is. Verified directly (see notebooks/08_faithfulness_check.ipynb):
the *same* real, correct, well-grounded answer scored 0.0013 with its
citation intact vs. 0.998 with it stripped -- almost exactly the same score
a genuinely fabricated answer got. Left unfixed, this guardrail would
refuse or regenerate essentially every real answer, faithful or not.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from llama_index.core.schema import NodeWithScore

from rag.guardrails.types import FaithfulnessVerdict
from rag.utils.helper_funcs import get_logger

logger = get_logger(__name__)

# Matches the "(source_file, p.page_number)" citations Stage 1's prompts
# require -- e.g. "(Fitting_a_Bass_Bar.pdf, p.15)". Deliberately permissive
# about what's inside the parens before the page marker (filenames vary)
# rather than trying to enumerate every possible source_file shape.
_CITATION_RE = re.compile(r"\([^()]*,\s*p\.\d+\)")


def _strip_citations(text: str) -> str:
    return re.sub(r"\s+", " ", _CITATION_RE.sub("", text)).strip()


@lru_cache(maxsize=4)
def _get_model(model_name: str):
    from sentence_transformers import CrossEncoder

    logger.debug(f"Loading faithfulness cross-encoder {model_name}...")
    return CrossEncoder(model_name)


def _score_from_output(model, raw_output: np.ndarray) -> float:
    """Normalize a CrossEncoder.predict() output for one pair into a single
    faithfulness score in [0, 1] (higher = more faithful).

    - 3-way NLI models (id2label has "entailment", e.g. the default
      `cross-encoder/nli-deberta-v3-base`): softmax the logits, return
      P(entailment).
    - Single-score models (e.g. Vectara's hallucination_evaluation_model,
      which outputs P(consistent) directly): return the raw score as-is.
    """
    output = np.asarray(raw_output)
    if output.ndim == 0 or output.shape == (1,):
        return float(output)

    id2label: dict[int, str] = getattr(model.config, "id2label", {})
    entailment_idx = next(
        (idx for idx, label in id2label.items() if label.lower() == "entailment"), None
    )
    if entailment_idx is None:
        raise ValueError(
            f"Faithfulness model output has shape {output.shape} but no 'entailment' label "
            f"found in id2label={id2label} -- don't know how to reduce it to a single score."
        )
    probs = np.exp(output) / np.exp(output).sum()
    return float(probs[entailment_idx])


def score_faithfulness(answer: str, context: str, model_name: str) -> float:
    """Real model call: score(answer, context) -> float in [0, 1].

    Citations are stripped from `answer` first -- see module docstring.
    """
    model = _get_model(model_name)
    raw_output = model.predict([(context, _strip_citations(answer))])[0]
    return _score_from_output(model, raw_output)


def check_faithfulness(
    answer: str, source_nodes: list[NodeWithScore], threshold: float, model_name: str
) -> FaithfulnessVerdict:
    context = "\n\n".join(n.node.get_content() for n in source_nodes)
    score = score_faithfulness(answer, context, model_name)
    return FaithfulnessVerdict(
        passed=score >= threshold, score=score, threshold=threshold, model_name=model_name
    )
