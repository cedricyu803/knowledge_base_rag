# knowledge_base_rag

A pedagogical, production-lean RAG (Retrieval-Augmented Generation) system.
The goal isn't just a working RAG — it's a RAG that's properly
**benchmarked** (retrieval + generation metrics, labelled eval + LLM-as-judge)
and **hardened against hallucination** (cite-or-refuse prompting, a
retrieval-confidence gate, and a post-hoc faithfulness check), built in
three stages.

Stack: [LlamaIndex](https://docs.llamaindex.ai/), [Docling](https://github.com/docling-project/docling)
(layout-aware PDF parsing), FastAPI + Streamlit (Stage 3), open-source
embeddings/reranking (HuggingFace), pluggable LLM (Gemini by default,
OpenAI/Anthropic swappable via config).

## Roadmap

- [x] **Stage 1 — Dev RAG**: layout-aware ingestion (text/tables/pictures),
      hybrid (dense + BM25) retrieval with optional reranking, cite-or-refuse
      generation, a Streamlit dev-tuning UI, walkthrough notebooks. See
      [docs/STAGE1_README.md](docs/STAGE1_README.md).
- [x] **Stage 2 — Benchmarking suite**: labelled retrieval metrics
      (Recall@k, NDCG@k, MRR, ...) and generation metrics (faithfulness,
      relevancy, correctness) via LlamaIndex evaluators + a RAGAS
      cross-check, swept across retrieval/generation parameters. See
      [docs/STAGE2_README.md](docs/STAGE2_README.md).
- [ ] **Stage 3 — MVP**: FastAPI backend + Streamlit chat frontend, chat
      session logging, and a guardrail pipeline (retrieval-confidence gate
      + post-hoc faithfulness check on top of Stage 1's prompting).

*(This section is updated as each stage lands — see `docs/` for the
detailed, stage-specific write-ups.)*

## Docs

- [docs/PLAN.md](docs/PLAN.md) — the full architecture plan across all
  three stages, including the reasoning behind each major design choice.
- [docs/STAGE1_README.md](docs/STAGE1_README.md) — Stage 1 setup, usage,
  and architecture in detail.
- [docs/STAGE1_NOTES.md](docs/STAGE1_NOTES.md) — issues hit while building
  Stage 1 and the detailed task log.
- [docs/STAGE2_README.md](docs/STAGE2_README.md) — Stage 2 setup, usage,
  and architecture in detail.
- [docs/STAGE2_NOTES.md](docs/STAGE2_NOTES.md) — issues hit while building
  Stage 2 and the detailed task log.

## Quick start

See [docs/STAGE1_README.md](docs/STAGE1_README.md#setup) for full setup
instructions. Short version:

```bash
python -m venv .venv
.venv/Scripts/activate       # or .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
pip install -e .
cp .env.example .env         # fill in GEMINI_API_KEY (or switch provider)
streamlit run app_dev.py
python -m rag.eval.run_benchmark --include-generation  # run benchmark
```
