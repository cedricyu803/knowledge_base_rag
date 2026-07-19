"""Smoke test for `rag.guardrails.faithfulness_check` against the real,
local, free NLI cross-encoder (downloads once via Hugging Face Hub, cached
after -- no API key, no paid call). Asserts relative score ordering on
hand-written pairs rather than exact magnitudes, so it stays robust to
model-version score drift (same reasoning as Stage 1's local-model tests).
"""

from __future__ import annotations

from llama_index.core.schema import NodeWithScore, TextNode

from rag.config import settings
from rag.guardrails.faithfulness_check import (
    _strip_citations,
    check_faithfulness,
    score_faithfulness,
)

MODEL_NAME = settings.faithfulness_model

GROUNDED_CONTEXT = (
    "The violin's upper bouts are markedly narrower on the long pattern "
    "instruments because the outline was derived from Stradivari's "
    "preceding, considerably shorter form."
)
GROUNDED_ANSWER = (
    "The upper bouts are narrower on the long pattern violins because the "
    "outline derived from the earlier, shorter form."
)
UNFAITHFUL_ANSWER = (
    "The violin's upper bouts are wider on the long pattern instruments "
    "because Stradivari imported a new type of maple from Bosnia that year."
)


def test_strip_citations_removes_trailing_source_page_marker():
    text = "The bass bar's purpose is support (Fitting_a_Bass_Bar.pdf, p.15)."
    assert _strip_citations(text) == "The bass bar's purpose is support ."


def test_strip_citations_removes_multiple_citations():
    text = "Claim one (Some_File.pdf, p.3). Claim two (Another File Name.pdf, p.12)."
    stripped = _strip_citations(text)
    assert "p.3" not in stripped
    assert "p.12" not in stripped
    assert "Claim one" in stripped
    assert "Claim two" in stripped


def test_strip_citations_leaves_uncited_text_unchanged():
    text = "This sentence has no citation at all."
    assert _strip_citations(text) == text


def test_grounded_answer_scores_higher_than_unfaithful_answer():
    grounded_score = score_faithfulness(GROUNDED_ANSWER, GROUNDED_CONTEXT, MODEL_NAME)
    unfaithful_score = score_faithfulness(UNFAITHFUL_ANSWER, GROUNDED_CONTEXT, MODEL_NAME)

    assert 0.0 <= grounded_score <= 1.0
    assert 0.0 <= unfaithful_score <= 1.0
    assert grounded_score > unfaithful_score


def test_grounded_answer_with_citation_still_scores_high():
    # Regression test: a real, correct, well-grounded answer with its
    # required (source_file, p.page_number) citation intact used to score
    # near 0 (the citation string isn't literally in the context, so an
    # unstripped NLI model reads it as unsupported) -- see
    # notebooks/08_faithfulness_check.ipynb and the module docstring.
    cited_answer = GROUNDED_ANSWER + " (Chap_06_Labels_PRN.pdf, p.14)."
    score = score_faithfulness(cited_answer, GROUNDED_CONTEXT, MODEL_NAME)
    assert score > 0.8


def test_check_faithfulness_verdict_shape():
    source_nodes = [NodeWithScore(node=TextNode(text=GROUNDED_CONTEXT), score=1.0)]

    passing = check_faithfulness(
        GROUNDED_ANSWER, source_nodes, threshold=0.5, model_name=MODEL_NAME
    )
    assert passing.passed is True
    assert passing.threshold == 0.5
    assert passing.model_name == MODEL_NAME

    failing = check_faithfulness(
        UNFAITHFUL_ANSWER, source_nodes, threshold=0.9, model_name=MODEL_NAME
    )
    assert failing.passed is False
