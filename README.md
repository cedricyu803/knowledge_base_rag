# knowledge_base_rag

A pedagogical, production-lean RAG (Retrieval-Augmented Generation) system.
The goal isn't just a working RAG — it's a RAG that's properly
**benchmarked** (retrieval + generation metrics, labelled eval + LLM-as-judge)
and **hardened against hallucination** (cite-or-refuse prompting, a
retrieval-confidence gate, and a post-hoc faithfulness check), built in
four stages.

Stack: [LlamaIndex](https://docs.llamaindex.ai/), [Docling](https://github.com/docling-project/docling)
(layout-aware PDF parsing), FastAPI + Streamlit (Stage 3), open-source
embeddings/reranking/faithfulness-check (HuggingFace), pluggable LLM
(Gemini by default, OpenAI/Anthropic swappable via config).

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
- [x] **Stage 2b — Guardrail pipeline**: a retrieval-confidence gate
      (refuses before spending an LLM call) + a post-hoc faithfulness check
      (local NLI cross-encoder, one stricter-prompt retry before falling
      back to refusal) on top of Stage 1's cite-or-refuse prompting, both
      thresholds calibrated against a labelled + hand-written adversarial
      query set rather than guessed. See
      [docs/STAGE2B_README.md](docs/STAGE2B_README.md).
- [ ] **Stage 3 — MVP**: FastAPI backend + Streamlit chat frontend and chat
      session logging, wrapping Stage 2b's already-built, already-calibrated
      guardrail pipeline.

*(This section is updated as each stage lands — see `docs/` for the
detailed, stage-specific write-ups.)*

## Docs

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md) — the "why," in depth: every
  RAG component explained (parsing → chunking → retrieval → reranking →
  generation → guardrails), the evaluation strategy, the parameter-tuning
  strategy, and the guardrail-calibration methodology, each ending in a
  plain-English summary for explaining this system to a non-technical
  audience. Start here if you're new to RAG or need to explain this system
  to someone else; start with the stage READMEs below if you just need
  setup/usage instructions.
- [docs/PLAN.md](docs/PLAN.md) — the full architecture plan across all
  stages, including the reasoning behind each major design choice.
- [docs/STAGE1_README.md](docs/STAGE1_README.md) — Stage 1 setup, usage,
  and architecture in detail.
- [docs/STAGE1_NOTES.md](docs/STAGE1_NOTES.md) — issues hit while building
  Stage 1 and the detailed task log.
- [docs/STAGE2_README.md](docs/STAGE2_README.md) — Stage 2 setup, usage,
  and architecture in detail.
- [docs/STAGE2_NOTES.md](docs/STAGE2_NOTES.md) — issues hit while building
  Stage 2 and the detailed task log.
- [docs/STAGE2B_README.md](docs/STAGE2B_README.md) — Stage 2b setup,
  usage, and architecture in detail.
- [docs/STAGE2B_NOTES.md](docs/STAGE2B_NOTES.md) — issues hit while
  building Stage 2b (including two real bugs found via end-to-end
  execution, not just code review) and the detailed task log.

## Notebooks

Walkthrough notebooks live in `notebooks/`, one set per stage
(`01`–`03` Stage 1, `04`–`06` Stage 2, `07`–`09` Stage 2b), each executed
end to end for real rather than just spot-checked — see the stage READMEs
above for what each one covers. `10a`–`10c` are end-to-end demo notebooks
(indexing/retrieval/reranking, retrieval-metric tuning, and the full query
engine with generation tuning) tying the earlier per-concept notebooks
together into a single walkthrough; **currently in progress, not yet
covered by a stage README.**

## Quick start

See [docs/STAGE1_README.md](docs/STAGE1_README.md#setup) for full setup
instructions. Short version:

```bash
python -m venv .venv
.venv/Scripts/activate       # or .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
pip install -e .
cp .env.example .env         # fill in GEMINI_API_KEY (or switch provider)
streamlit run app_dev.py     # check "Enable guardrail pipeline" for Stage 2b
python -m rag.eval.run_benchmark --include-generation  # run benchmark
```

Note: `eval` is a submodule of `rag` (`rag.eval`, i.e.
`src/rag/eval/`), not a top-level package — every `eval.*` import/CLI
invocation in this project is `rag.eval.*`.
