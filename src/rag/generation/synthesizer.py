"""Response synthesis: turns retrieved nodes + the query into a final answer.

`response_mode` is the key parameter here and is worth understanding
concretely, since it changes hallucination risk, not just latency/cost:

- "compact" (default): stuffs as many retrieved chunks as fit into a
  single prompt and asks the LLM once. Fewer LLM calls, and the model sees
  all evidence at once so it can reconcile/contradict across chunks.
- "refine": starts an answer from the first chunk, then walks through the
  rest one at a time asking the LLM to revise its answer with each new
  chunk. More LLM calls, and each step only sees the previous answer plus
  one new chunk — errors or unsupported claims introduced early can
  compound instead of being caught by seeing everything at once.
- "tree_summarize": recursively summarises chunks pairwise/bottom-up into
  a final answer. Useful for large context that doesn't fit in one prompt
  (e.g. aggregating across the whole knowledge base), but not necessary at
  Stage 1's top_k scale.

Stage 2 benchmarks compact vs refine directly on the faithfulness metric to
make this concrete rather than taking it on faith.
"""

from __future__ import annotations

from llama_index.core import get_response_synthesizer
from llama_index.core.response_synthesizers import BaseSynthesizer

from rag.config import ResponseMode
from rag.generation.prompts import QA_TEMPLATE, REFINE_TEMPLATE


def build_synthesizer(response_mode: ResponseMode = ResponseMode.COMPACT) -> BaseSynthesizer:
    return get_response_synthesizer(
        response_mode=response_mode.value,
        text_qa_template=QA_TEMPLATE,
        refine_template=REFINE_TEMPLATE,
    )
