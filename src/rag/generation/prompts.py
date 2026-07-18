"""Prompt templates enforcing "cite-or-refuse" behaviour.

These are the first anti-hallucination lever. The other two — retrieval
confidence gating and a post-hoc faithfulness check — are added in Stage 2b
(`rag/guardrails/`); the stricter templates at the bottom of this file are
what Stage 2b's `guardrails.pipeline` uses for its single regeneration
attempt when the post-hoc faithfulness check fails on a first-pass answer.
By default, LlamaIndex renders each node's `metadata` ahead of its text
when building the context block the LLM sees (via `TextNode.text_template`
/ `metadata_template`), so as long as `source_file` / `page_number` are set
as node metadata (done in `ingestion/parser.py`), the model has what it
needs to cite them — the prompts below just insist that it does, and that
it says so plainly when the context doesn't answer the question instead of
filling the gap with plausible-sounding text.
"""

from __future__ import annotations

from llama_index.core import PromptTemplate

# Single source of truth for the refusal string: both the LLM (via the
# templates below) and Stage 2b's confidence gate (which refuses without
# ever calling the LLM) need to say exactly the same thing, so a future
# frontend can pattern-match on one string to render an "insufficient
# evidence" state regardless of which guardrail stage triggered it.
REFUSAL_MESSAGE = "I don't have enough information in the knowledge base to answer that."

QA_TEMPLATE = PromptTemplate(
    "You are answering questions using ONLY the context below, drawn from a "
    "knowledge base of source documents. Each context chunk is preceded by "
    "its metadata (e.g. source_file, page_number).\n"
    "\n"
    "Rules:\n"
    "1. Answer using only information present in the context. Do not use "
    "outside knowledge, even if you are confident about it.\n"
    "2. After every claim, cite the source in the form (source_file, "
    "p.page_number).\n"
    "3. If the context does not contain enough information to answer the "
    f'question, respond exactly with: "{REFUSAL_MESSAGE}" Do not guess or '
    "fill gaps.\n"
    "\n"
    "Context:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Answer: "
)

REFINE_TEMPLATE = PromptTemplate(
    "You are refining an existing answer using additional context, drawn "
    "from a knowledge base of source documents. Each context chunk is "
    "preceded by its metadata (e.g. source_file, page_number).\n"
    "\n"
    "Existing answer:\n"
    "{existing_answer}\n"
    "\n"
    "New context:\n"
    "---------------------\n"
    "{context_msg}\n"
    "---------------------\n"
    "Rules:\n"
    "1. Only use the new context to add, correct, or narrow the existing "
    "answer. Never introduce information absent from the new context.\n"
    "2. Cite every new claim as (source_file, p.page_number).\n"
    "3. If the new context is not relevant, keep the existing answer "
    "unchanged.\n"
    "4. If neither the existing answer nor the new context actually "
    f'answers the question, respond exactly with: "{REFUSAL_MESSAGE}"\n'
    "\n"
    "Question: {query_str}\n"
    "Refined answer: "
)

# --- Stage 2b: stricter regeneration templates ----------------------------
# Used for the single retry `guardrails.pipeline.answer_query` makes when
# the post-hoc faithfulness check scores the first-pass answer below
# `faithfulness_threshold`. Same context/nodes are reused (no re-retrieval)
# -- only the instructions tighten, trading recall of claims for precision.

STRICT_QA_TEMPLATE = PromptTemplate(
    "Your previous answer to this question could not be verified as fully "
    "supported by the context below (an automated faithfulness check "
    "failed). Answer again, more conservatively, using ONLY the context, "
    "drawn from a knowledge base of source documents. Each context chunk is "
    "preceded by its metadata (e.g. source_file, page_number).\n"
    "\n"
    "Rules:\n"
    "1. Only include a claim if it is directly stated or a close paraphrase "
    "of the context -- no inference, synthesis across chunks, or filling "
    "gaps.\n"
    "2. Cite every sentence, not just every claim, as (source_file, "
    "p.page_number).\n"
    "3. If you are not fully certain a claim is directly supported, omit "
    f"it. If nothing in the context is directly on point, respond exactly "
    f'with: "{REFUSAL_MESSAGE}"\n'
    "\n"
    "Context:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Answer: "
)

STRICT_REFINE_TEMPLATE = PromptTemplate(
    "Your previous answer to this question could not be verified as fully "
    "supported by its context (an automated faithfulness check failed). "
    "Refine again, more conservatively, using additional context drawn from "
    "a knowledge base of source documents. Each context chunk is preceded "
    "by its metadata (e.g. source_file, page_number).\n"
    "\n"
    "Existing answer:\n"
    "{existing_answer}\n"
    "\n"
    "New context:\n"
    "---------------------\n"
    "{context_msg}\n"
    "---------------------\n"
    "Rules:\n"
    "1. Only use the new context to add, correct, or narrow the existing "
    "answer, and only if it is directly stated or a close paraphrase -- no "
    "inference or synthesis across chunks.\n"
    "2. Cite every sentence, not just every claim, as (source_file, "
    "p.page_number).\n"
    "3. If the new context is not directly relevant, keep the existing "
    "answer unchanged.\n"
    "4. If you are not fully certain the existing answer or the new context "
    f"directly supports a claim, omit it. If nothing is directly on point, "
    f'respond exactly with: "{REFUSAL_MESSAGE}"\n'
    "\n"
    "Question: {query_str}\n"
    "Refined answer: "
)
