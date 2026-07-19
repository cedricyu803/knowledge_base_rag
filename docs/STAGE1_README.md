# Stage 1 — Dev RAG

Status: **complete**. This is the first of three stages toward a benchmarked,
anti-hallucination-hardened RAG (see [PLAN.md](PLAN.md) for the full
roadmap). For the blow-by-blow of issues hit while building this and the
detailed task log, see [STAGE1_NOTES.md](STAGE1_NOTES.md).

## What this stage delivers

- **Layout-aware ingestion** (Docling) — PDFs are parsed into typed
  elements (text, table, picture, heading) with page number and section
  metadata preserved, not flattened into plain text.
- **Hybrid retrieval** — a dense (HuggingFace embedding) retriever fused
  with a hand-rolled BM25 sparse retriever, combined via relative-score
  fusion.
- **Optional cross-encoder reranking** as a second, more accurate but more
  expensive pass over a wider candidate set.
- **Cite-or-refuse generation** — prompts that require citing
  `(source_file, page)` per claim and instruct the model to say so plainly
  when the retrieved context doesn't answer the question, plus a choice of
  response synthesis strategies (`compact` / `refine` / `tree_summarize`).
- **In-memory, persisted vector index** — no external vector database yet
  (an explicit, deferred extension point); everything sits behind
  LlamaIndex's `Settings`/`StorageContext` abstractions so swapping one in
  later doesn't touch retrieval/query code.
- **A Streamlit dev-tuning app** (`app_dev.py`) for live-adjusting
  retrieval/generation parameters and inspecting retrieved sources
  side-by-side with the answer.
- **Three walkthrough notebooks** (`notebooks/`) demonstrating parsing,
  chunking, hybrid retrieval, reranking, and response synthesis in
  isolation.
- **Local dev tooling**: `ruff` (lint + format) via a git pre-commit hook,
  plus `bandit` and `pip-audit` available to run locally.
- **CI security scanning**: GitHub Actions workflow running `pip-audit`,
  `bandit`, and `gitleaks` on push/PR/weekly schedule, plus Dependabot for
  dependency update PRs.

## Pipeline flow

```
knowledge_base/*.pdf
  -> ingestion/parser.py       Docling: PDF -> typed elements (text/table/
                                picture/heading) + page/section metadata
  -> ingestion/chunking.py     SentenceSplitter for prose; table/picture
                                elements kept as single, unsplit nodes
  -> ingestion/pipeline.py     VectorStoreIndex (embeddings) + persist to
                                data/storage/ (get_or_build_index caches)
  -> retrieval/hybrid.py       dense retriever + BM25Retriever -> fused via
                                QueryFusionRetriever (hybrid_alpha weight)
  -> retrieval reranker         optional SentenceTransformerRerank
     (config.py build_reranker) postprocessor (rerank_enabled)
  -> generation/synthesizer.py  response_mode (compact/refine/tree_summarize)
     + generation/prompts.py    with cite-or-refuse QA/refine templates
  -> query_engine.py             assembles retriever + postprocessors +
                                 synthesizer into one RetrieverQueryEngine
```

`query_engine.build_query_engine()` is the single assembly point — the dev
app, notebooks, and (later) Stage 2's benchmark runner all call it, so
tuning a parameter means changing `Settings`, never editing the pipeline
in more than one place.

## Repo layout (Stage 1)

```
knowledge_base_rag/
  knowledge_base/                 # PDFs (gitignored, user-supplied content)
  data/storage/                   # persisted index (gitignored, regenerable)
  docs/                           # all markdown docs live here
    PLAN.md                       # full 3-stage architecture plan
    STAGE1_README.md              # this file
    STAGE1_NOTES.md               # issues encountered + detailed to-do log
  notebooks/
    01_parsing_and_chunking.ipynb
    02_hybrid_retrieval.ipynb     # includes reranker walkthrough
    03_synthesis_and_query_engine.ipynb
  src/rag/
    config.py                     # Settings (pydantic-settings) + LLM/
                                   # embedding/reranker builders — single
                                   # source of truth for every tunable
    ingestion/
      parser.py                   # Docling -> RawElement
      chunking.py                 # RawElement -> TextNode
      pipeline.py                 # build/load/get_or_build_index
    retrieval/
      hybrid.py                   # BM25Retriever + build_hybrid_retriever
    generation/
      prompts.py                  # QA_TEMPLATE / REFINE_TEMPLATE
      synthesizer.py               # build_synthesizer
    query_engine.py                # build_query_engine (the assembly point)
    utils/helper_funcs.py          # get_logger
  app_dev.py                       # Streamlit dev-tuning UI
  .env.example                     # template — currently gitignored, see
                                    # STAGE1_NOTES.md caveat
  requirements.txt
  pyproject.toml                   # ruff config + editable package config
  .git/hooks/pre-commit             # ruff check --fix + ruff format
  .github/dependabot.yml
  .github/workflows/security.yml   # pip-audit, bandit, gitleaks
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate          # or .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
pip install -e .                # registers `rag` as an importable package
cp .env.example .env            # then fill in GEMINI_API_KEY (or switch
                                 # LLM_PROVIDER to openai/anthropic)
```

Tested against Python 3.14.6 on Windows. If your network runs a
TLS-intercepting proxy/VPN/antivirus, `huggingface.co` model downloads may
fail SSL verification even though PyPI works fine — `pip-system-certs`
(already in `requirements.txt`) fixes this by pointing Python at the same
root CAs Windows trusts. See issue #4 in
[STAGE1_NOTES.md](STAGE1_NOTES.md) if you hit this.

## Running it

- **First run / re-ingest**: `get_or_build_index()` parses PDFs and builds
  the index automatically if `data/storage/` doesn't have one yet — no
  separate ingestion command needed, just run the dev app or a notebook.
  Delete `data/storage/` to force a full re-parse (needed after changing
  `chunk_size`/`chunk_overlap`, since that requires re-chunking, not just
  re-embedding).
- **Dev app**: `streamlit run app_dev.py` — live sliders for `top_k`,
  `hybrid_alpha`, rerank on/off + `rerank_top_n`, and `response_mode`,
  showing retrieved sources alongside the answer.
- **Notebooks**: `jupyter lab notebooks/` — run in order (01 → 02 → 03) the
  first time, since 02/03 assume an index already exists.

## Key parameters to know

| Parameter | Where | What it controls |
|---|---|---|
| `chunk_size` / `chunk_overlap` | `config.py` | Prose chunking granularity (tables/pictures are never split, regardless) |
| `top_k` | `config.py` | How many nodes each retriever (dense, BM25) returns before fusion |
| `hybrid_alpha` | `config.py` | Weight on the dense retriever in fusion; sparse gets `1 - hybrid_alpha` |
| `rerank_enabled` / `rerank_top_n` / `rerank_model` | `config.py` | Whether/how much a cross-encoder reranks the fused candidates |
| `response_mode` | `config.py` | `compact` (default, one-shot, all evidence at once) vs `refine` (sequential, can drift) vs `tree_summarize` (hierarchical, for large fan-out) |
| `llm_provider` | `config.py` | `gemini` / `openai` / `anthropic` — swappable without touching pipeline code |
| `embedding_model` / `rerank_model` | `config.py` | Always open-source/local (HuggingFace) — only the LLM call is a paid API |

Full env var reference is in `.env.example`.

## Known caveats

- **`.git/hooks/pre-commit` is not tracked by git** — it only applies on
  this machine, won't come along on a clone. Migrate to a tracked
  `.pre-commit-config.yaml` (the `pre-commit` framework) if this repo is
  ever shared with others.
- **`.env.example` is currently gitignored** (a blanket `.env*`-style rule
  in `.gitignore`), which means it can't actually be committed/shared via
  git despite being a template, not a secret. Worth revisiting that
  `.gitignore` line if you want a new clone to have a working setup
  template out of the box.
- **Gemini model names churn** — `gemini_model` in `config.py` has already
  needed updating once after Google deprecated the original default.
  Check https://ai.google.dev/gemini-api/docs/models if the LLM call
  starts failing with a 404.
- Local pre-commit currently runs `ruff` only; Bandit/Gitleaks run in CI.
  Adding them locally too was discussed but not completed (Gitleaks needs
  a separately-installed binary, not a pip package).

## Deferred to later stages

- **Stage 2 — Benchmarking suite** (complete — see
  [STAGE2_README.md](STAGE2_README.md)): labelled retrieval metrics (Hit
  Rate, MRR, Recall@k, NDCG@k), generation metrics (faithfulness,
  relevancy, correctness) via LlamaIndex evaluators + RAGAS cross-check,
  and a parameter-sweep benchmark runner.
- **Stage 2b — Guardrail pipeline** (complete — see
  [STAGE2B_README.md](STAGE2B_README.md)): a retrieval-confidence gate +
  post-hoc faithfulness check (local NLI cross-encoder) on top of the
  cite-or-refuse prompting already in place here, calibrated using Stage
  2's labelled set plus a hand-written adversarial query set.
- **Stage 3 — MVP**: FastAPI backend, Streamlit chat frontend, and SQLite
  chat logging wrapping Stage 2b's guardrail pipeline.
- Other extension points (vector DB swap, image captioning, MLflow
  experiment tracking) are listed in [PLAN.md](PLAN.md).
