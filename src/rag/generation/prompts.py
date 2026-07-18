"""Prompt templates enforcing "cite-or-refuse" behaviour.

These are the first anti-hallucination lever (the others — retrieval
confidence gating and a post-hoc faithfulness check — are added in Stage
3). By default, LlamaIndex renders each node's `metadata` ahead of its text
when building the context block the LLM sees (via `TextNode.text_template`
/ `metadata_template`), so as long as `source_file` / `page_number` are set
as node metadata (done in `ingestion/parser.py`), the model has what it
needs to cite them — the prompt below just insists that it does, and that
it says so plainly when the context doesn't answer the question instead of
filling the gap with plausible-sounding text.
"""

from __future__ import annotations

from llama_index.core import PromptTemplate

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
    "question, respond exactly with: \"I don't have enough information in "
    'the knowledge base to answer that." Do not guess or fill gaps.\n'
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
    "answers the question, respond exactly with: \"I don't have enough "
    'information in the knowledge base to answer that."\n'
    "\n"
    "Question: {query_str}\n"
    "Refined answer: "
)
