# Stage 2 — Benchmarking Suite

Status: **complete**. This is the second of three stages toward a
benchmarked, anti-hallucination-hardened RAG (see [PLAN.md](PLAN.md) for
the full roadmap). For the blow-by-blow of issues hit while building this
and the detailed task log, see [STAGE2_NOTES.md](STAGE2_NOTES.md).

## What this stage delivers

- **A labelled QA eval set** (`rag/eval/dataset_gen.py`) — LLM-generated
  (question, gold answer) pairs sampled from the indexed nodes, each tied
  back to its source node id, written to `data/eval/qa_dataset.jsonl` as
  plain jsonl specifically so it's easy to hand-curate (delete/edit lines)
  down to a trusted subset.
- **Hand-rolled retrieval metrics** (`rag/eval/retrieval_metrics.py`) — Hit
  Rate, MRR, Recall@k, Precision@k, NDCG@k implemented from their
  definitions, cross-checked against LlamaIndex's own `RetrieverEvaluator`
  on the same dataset (they agree in every run so far — see the notebooks).
- **Generation metrics** (`rag/eval/generation_metrics.py`) — LlamaIndex's
  `FaithfulnessEvaluator` (the core anti-hallucination signal),
  `RelevancyEvaluator`, and `CorrectnessEvaluator`, plus an independent
  RAGAS cross-check (`faithfulness`, `answer_relevancy`,
  `context_precision`, `context_recall`) reusing the same configured LLM/
  embeddings via ragas's LlamaIndex wrappers.
- **A config-sweep benchmark runner** (`rag/eval/run_benchmark.py`) — sweeps
  `top_k` x `hybrid_alpha` x `rerank_enabled` (retrieval metrics, always)
  and optionally `rerank_enabled` x `response_mode` (generation metrics,
  `--include-generation`), writing one result file per config plus a
  comparison CSV — the actual evidence for picking a config, not just a
  single number.
- **Three walkthrough notebooks** (`notebooks/04`–`06`) building the QA
  set, comparing hand-rolled vs. LlamaIndex retrieval metrics side by
  side, and running generation metrics + a mini sweep — same "see the
  mechanics" role Stage 1's notebooks played for ingestion/retrieval.
- **Unit tests** (`tests/test_retrieval_metrics.py`) for the hand-rolled
  formulas — pure math, no API calls, so the metrics are verified correct
  independently of any live index or model.

## Pipeline flow

```
data/eval/qa_dataset.jsonl
  <- rag/eval/dataset_gen.py        sample nodes -> one LLM call each ->
                                  (question, gold_answer, relevant_node_ids)

qa_dataset.jsonl + a retriever
  -> rag/eval/retrieval_metrics.py   hand-rolled Hit Rate/MRR/Recall@k/
                                  Precision@k/NDCG@k, cross-checked against
                                  LlamaIndex's RetrieverEvaluator

qa_dataset.jsonl + a query engine
  -> rag/eval/generation_metrics.py  Faithfulness/Relevancy/Correctness
                                  (LlamaIndex) + Faithfulness/Answer
                                  Relevancy/Context Precision/Context
                                  Recall (RAGAS, optional)

rag/config.py sweep grid
  -> rag/eval/run_benchmark.py       rebuilds the retriever/query engine per
                                  config via the *same* rag.query_engine /
                                  rag.retrieval.hybrid Stage 1 uses, runs
                                  both metric modules, writes
                                  data/eval/results/*.json + comparison.csv
```

`rag/eval/run_benchmark.py` never re-implements retrieval/generation assembly
— it calls Stage 1's `rag.retrieval.hybrid.build_hybrid_retriever` and
`rag.query_engine.build_query_engine` directly, so tuning still means
"change `Settings`", never "edit the pipeline in two places."

## Repo layout (Stage 2 additions)

```
knowledge_base_rag/
  data/eval/
    qa_dataset.jsonl               # labelled eval set (gitignored, regenerable)
    results/                       # one file per benchmark config + comparison.csv
  docs/
    STAGE2_README.md                # this file
    STAGE2_NOTES.md                 # issues encountered + detailed to-do log
  notebooks/
    04_eval_dataset_generation.ipynb
    05_retrieval_metrics.ipynb      # hand-rolled vs LlamaIndex, side by side
    06_generation_metrics_and_benchmark.ipynb
  src/
    rag/eval/
      dataset_gen.py                 # sample nodes -> LLM QA generation -> qa_dataset.jsonl
      retrieval_metrics.py           # hand-rolled metrics + LlamaIndex RetrieverEvaluator cross-check
      generation_metrics.py          # LlamaIndex evaluators + lazy RAGAS cross-check
      run_benchmark.py               # config sweep -> data/eval/results/
  tests/
    test_retrieval_metrics.py        # pure-math unit tests, no API calls
```

## Setup

Same venv as Stage 1, plus:

```bash
pip install -r requirements.txt   # now also installs ragas and pytest
```

`ragas` needs the **Microsoft C++ Build Tools** ("Desktop development with
C++" workload) installed on Windows/Python 3.14 to build its
`scikit-network` dependency — no prebuilt wheel exists for that
combination yet. See [STAGE2_NOTES.md](STAGE2_NOTES.md) for the full story.
If you don't want that dependency, everything except
`rag.eval.generation_metrics.evaluate_ragas` works without `ragas` installed
(the import is lazy).

## Running it

- **Generate the QA eval set**: `python -m rag.eval.dataset_gen` (writes
  `data/eval/qa_dataset.jsonl`, sampling `Settings.eval_sample_size` nodes
  — 30 by default, one Gemini call each). Re-run any time; it overwrites
  the file. Hand-curate the result afterward — auto-generated pairs alone
  aren't a trustworthy gold set (see PLAN.md).
- **Run the benchmark sweep**: `python -m rag.eval.run_benchmark` (retrieval
  metrics only, cheap/local) or `python -m rag.eval.run_benchmark
  --include-generation --include-ragas` (adds real LLM calls per query per
  config — mind your Gemini quota with the full grid). `--sweep-chunking`
  additionally sweeps `chunk_size` against a fresh, unpersisted index per
  value (slow: re-parses the knowledge base each time).
- **Notebooks**: `jupyter lab notebooks/` — run `04` first (builds the QA
  set used by `05`/`06`), then `05`, then `06`.
- **Unit tests**: `pytest tests/test_retrieval_metrics.py` — no API calls,
  runs in seconds.

## Key parameters to know

| Parameter | Where | What it controls |
|---|---|---|
| `eval_sample_size` / `eval_seed` | `config.py` | How many nodes `dataset_gen` samples for QA generation, and the reproducible sampling seed |
| `eval_dataset_path` / `eval_results_dir` | `config.py` | Where the QA set and sweep results are read/written |
| `eval_llm_request_delay_seconds` | `config.py` | Seconds slept between successive LLM calls in `generation_metrics.py` (default 2.0) — raise this if you hit `429 RESOURCE_EXHAUSTED`, or set to `0` to disable |
| `RETRIEVAL_GRID` / `GENERATION_GRID` / `CHUNKING_GRID` | `rag/eval/run_benchmark.py` | The sweep grids (edit directly to change what gets compared) |
| `--include-generation` / `--include-ragas` / `--sweep-chunking` | `run_benchmark` CLI | Opt-in to the more expensive sweeps (real LLM calls, or a slow re-parse per chunk_size) |

## Known caveats

- **`ragas` needs MSVC Build Tools on Windows** to build its
  `scikit-network` dependency (no `cp314` wheel yet) — see
  [STAGE2_NOTES.md](STAGE2_NOTES.md).
- **A known ipykernel/`aiohttp` loop-context issue** can make the
  LLM-judge cells in notebook `06` raise `RuntimeError: Timeout should be
  used inside a task` on this Windows setup — unrelated to this project's
  code (the exact same calls succeed in a plain script, e.g. via
  `rag/eval/run_benchmark.py`). The notebook catches it and prints the
  equivalent CLI command to run instead; see STAGE2_NOTES.md for the
  underlying cause.
- **Full sweeps cost real Gemini quota.** `run_benchmark.py`'s default
  retrieval-only sweep makes no LLM calls, but `--include-generation`
  means one LLM call (plus judge calls) per query per config — keep the QA
  set and grids small unless you mean to spend the quota. A real run can
  still trip the free tier's per-minute rate limit (`429
  RESOURCE_EXHAUSTED`); `generation_metrics.py` throttles between calls
  via `eval_llm_request_delay_seconds` (default 2.0s) and caps ragas's own
  internal concurrency to 1 worker — raise the delay further if you still
  hit it.
- **`data/` is entirely gitignored** (inherited from Stage 1's
  `.gitignore`), so `qa_dataset.jsonl` and every `results/*.json` /
  `comparison.csv` are local-only and won't be committed. Worth revisiting
  if you want the benchmark evidence to travel with the repo.
- **`chunk_size`/`chunk_overlap` are excluded from the default sweep** —
  varying them needs a full Docling re-parse per value (`--sweep-chunking`
  opts in, but it's slow).

## Deferred to later stages

- **Stage 2b — Guardrail pipeline** (complete — see
  [STAGE2B_README.md](STAGE2B_README.md)): a confidence gate calibrated
  against this stage's retrieval-score distributions, plus a post-hoc
  faithfulness check (local NLI cross-encoder, not the LLM-judge
  evaluators built in this stage) with a single stricter-prompt
  regeneration attempt on failure.
- **Stage 3 — MVP**: FastAPI backend, Streamlit chat frontend, and SQLite
  chat logging wrapping Stage 2b's guardrail pipeline.
- Other extension points (vector DB swap, image captioning, MLflow
  experiment tracking) are listed in [PLAN.md](PLAN.md).
