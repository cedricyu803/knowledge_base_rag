# Stage 2b — Guardrail Pipeline

Status: **complete**. This is the guardrail pipeline pulled forward from
what was originally Stage 3 (see [PLAN.md](PLAN.md) for the full roadmap)
so it can be built and calibrated standalone against Stage 1's
`query_engine`, before Stage 3's FastAPI/Streamlit/SQLite wraps it. For the
blow-by-blow of issues hit while building this and the detailed task log,
see [STAGE2B_NOTES.md](STAGE2B_NOTES.md).

## What this stage delivers

- **A new `rag.guardrails` submodule** (`src/rag/guardrails/`, alongside
  `rag.ingestion`/`rag.retrieval`/`rag.generation`) implementing a
  three-part guardrail pipeline that runs on every query:
  1. **Confidence gate** (`confidence_gate.py`) — refuses *before* any LLM
     call if the top retrieved-node score is below a calibrated threshold.
     Pure decision logic, no model of its own.
  2. **Grounded generation** — reuses Stage 1's cite-or-refuse
     `QA_TEMPLATE`/`REFINE_TEMPLATE`, only reached if the gate passes.
  3. **Post-hoc faithfulness check** (`faithfulness_check.py`) — scores
     the generated answer against its retrieved context with a small,
     local, free NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`;
     Vectara's purpose-built hallucination model was tried first per
     PLAN.md but is incompatible with this environment's `transformers` —
     see STAGE2B_NOTES.md). Below threshold, one regeneration attempt runs
     with a stricter prompt (`STRICT_QA_TEMPLATE`/`STRICT_REFINE_TEMPLATE`,
     same retrieved nodes, no re-retrieval); if that still fails, the
     pipeline falls back to a refusal message instead of an unverified
     answer.
- **`rag.guardrails.pipeline.answer_query`** — the single orchestrating
  entry point, returning a `GuardrailResponse` (`types.py`) that carries
  everything Stage 3's future SQLite `guardrail_verdicts` table will need
  (`to_log_dict()`), without needing to touch this module again when that
  stage is built.
- **A hand-written adversarial query set** (`rag/eval/adversarial_dataset.py`,
  `data/eval/adversarial_queries.jsonl`) — 18 out-of-domain/near-domain
  queries the confidence gate should refuse, deliberately hand-written
  rather than LLM-generated (Stage 2's `qa_dataset.jsonl` is sampled *from*
  indexed nodes, so it structurally can't produce an unanswerable query).
- **Pure threshold-sweep logic** (`rag/eval/threshold_calibration.py`) reused
  for calibrating all three guardrail thresholds the same way: sweep
  candidate thresholds against `(score, should_pass)` pairs, pick the one
  with the best accuracy.
- **A calibrated, evidence-based set of defaults** — not guesses:
  `confidence_threshold=0.5087`, `confidence_threshold_rerank_on=0.0398`,
  `faithfulness_threshold=0.0845`, all derived in
  `notebooks/09_guardrail_pipeline_calibration.ipynb` from real sweeps over
  `qa_dataset.jsonl` + `adversarial_queries.jsonl`.
- **An opt-in guardrail toggle in `app_dev.py`** — "Enable guardrail
  pipeline" checkbox (default off), showing live gate/faithfulness
  verdicts and latencies next to the answer for interactive threshold
  tuning, on top of the static calibration notebook.
- **Three walkthrough notebooks** (`notebooks/07`–`09`) demonstrating the
  confidence gate, the faithfulness check, and the full pipeline +
  calibration in turn — same "see the mechanics, run it for real" role
  Stage 1/2's notebooks played, and where two real bugs (see
  STAGE2B_NOTES.md) were actually found.
- **Unit + smoke tests** (`tests/test_confidence_gate.py`,
  `tests/test_faithfulness_check.py`, `tests/test_pipeline.py`,
  `tests/test_threshold_calibration.py`) — pure logic is tested with no
  model or API calls; the faithfulness cross-encoder gets one real,
  local, free smoke test; the pipeline's branching is tested against a
  stub engine and injected fake scorer/regenerate function, so no test in
  this stage requires a paid LLM call.

## Pipeline flow

```
query
  -> query_engine.retrieve(query_bundle)   retrieval + reranker (if enabled),
                                             NO LLM call
  -> guardrails.confidence_gate            top_score >= threshold?
       .check_confidence                    NO  -> refuse, done (no LLM call)
                                             YES -> continue
  -> query_engine.synthesize(...)          LLM call (Stage 1's cite-or-refuse
                                             QA_TEMPLATE/REFINE_TEMPLATE)
  -> guardrails.faithfulness_check         score(answer, context) >= threshold?
       .score_faithfulness                  (citations stripped first)
                                             YES -> action=ANSWERED, done
                                             NO  -> regenerate once with
                                                    STRICT_QA_TEMPLATE, re-check
                                                    still fails -> refuse (fallback)
                                                    now passes -> ANSWERED

  => guardrails.pipeline.answer_query() returns one GuardrailResponse
     covering whichever path was taken, ready for Stage 3's logging
```

`answer_query` calls `query_engine.retrieve()`/`.synthesize()` directly
instead of `.query()` (which just chains them) — this is the one fact that
makes the whole pipeline possible without touching `query_engine.py`/
`retrieval/hybrid.py`: the confidence gate needs post-retrieval,
post-rerank scores *before* deciding whether to spend an LLM call at all.

## Repo layout (Stage 2b additions)

```
knowledge_base_rag/
  data/eval/
    adversarial_queries.jsonl        # hand-written out-of-domain/near-domain queries
  docs/
    STAGE2B_README.md                 # this file
    STAGE2B_NOTES.md                  # issues encountered + detailed to-do log
  notebooks/
    07_confidence_gate.ipynb          # scores, check_confidence, rerank vs. no rerank
    08_faithfulness_check.ipynb       # raw model output, citation-stripping bug + fix
    09_guardrail_pipeline_calibration.ipynb  # answer_query end to end + real calibration
  src/
    rag/
      generation/
        prompts.py                    # + REFUSAL_MESSAGE, STRICT_QA/REFINE_TEMPLATE
        synthesizer.py                 # build_synthesizer now takes template args
      guardrails/
        types.py                      # GuardrailAction/ConfidenceGateVerdict/
                                       # FaithfulnessVerdict/GuardrailResponse
        confidence_gate.py            # check_confidence (pure)
        faithfulness_check.py         # score_faithfulness/check_faithfulness
                                       # (+ citation stripping)
        pipeline.py                    # answer_query (the orchestrator)
      eval/                            # note: nested under rag/, imported as rag.eval.*
        adversarial_dataset.py          # hand-written adversarial query set
        threshold_calibration.py        # sweep_thresholds/best_threshold (pure)
  tests/
    test_confidence_gate.py           # pure, no model/API calls
    test_faithfulness_check.py        # citation-stripping unit tests + 1 real smoke test
    test_pipeline.py                  # pure, stubbed engine + fake scorer/regenerate
    test_threshold_calibration.py     # pure, no model/API calls
  app_dev.py                          # + opt-in guardrail toggle
```

## Setup

Same venv as Stage 1/2, plus:

```bash
pip install -r requirements.txt   # now also installs matplotlib (calibration plots)
```

No new dependency for the guardrails themselves — the faithfulness check's
`CrossEncoder` reuses `sentence-transformers`, already installed in Stage 1
for the reranker.

## Running it

- **Generate/regenerate the adversarial query set**: `python -m
  rag.eval.adversarial_dataset` (writes `data/eval/adversarial_queries.jsonl`
  — no LLM call, no index needed, just persists the hand-written constant
  in `rag/eval/adversarial_dataset.py`).
- **Use the guardrail pipeline directly**:
  ```python
  from rag.config import configure_llamaindex_settings, settings
  from rag.ingestion.pipeline import get_or_build_index
  from rag.query_engine import build_query_engine
  from rag.guardrails.pipeline import answer_query

  configure_llamaindex_settings(settings)
  index, nodes = get_or_build_index(settings)
  query_engine = build_query_engine(index, nodes, settings)

  result = answer_query(query_engine, "your question here", settings)
  print(result.action, result.answer)
  ```
- **Dev app with guardrails on**: `streamlit run app_dev.py`, then check
  "Enable guardrail pipeline" in the sidebar.
- **Re-run the threshold calibration**: `jupyter lab notebooks/`, run `09`
  (assumes an index and `qa_dataset.jsonl` already exist — run Stage 1/2's
  setup first if not). Update `Settings.confidence_threshold`/
  `confidence_threshold_rerank_on`/`faithfulness_threshold` with whatever
  the notebook prints if the knowledge base or datasets have changed
  meaningfully since the last calibration.
- **Notebooks**: `jupyter lab notebooks/` — run `07` then `08` then `09`
  (09 assumes both datasets from 07/08's setup and Stage 2's `qa_dataset.jsonl`
  already exist).
- **Unit tests**: `pytest tests/test_confidence_gate.py
  tests/test_faithfulness_check.py tests/test_pipeline.py
  tests/test_threshold_calibration.py` — no paid API calls; the
  faithfulness test downloads a small local model once (cached after).

## Key parameters to know

| Parameter | Where | What it controls |
|---|---|---|
| `confidence_threshold` | `config.py` | Top fused (no-rerank) retrieval score below which the gate refuses without calling the LLM |
| `confidence_threshold_rerank_on` | `config.py` | Same, but for the reranked score — calibrated separately since the *distribution* differs sharply from the fused score even though both are `[0, 1]` |
| `faithfulness_model` | `config.py` | Local NLI cross-encoder used for the post-hoc faithfulness check (`cross-encoder/nli-deberta-v3-base` by default) |
| `faithfulness_threshold` | `config.py` | Minimum P(entailment) for a generated answer to be accepted |
| `guardrail_regenerate_on_faithfulness_fail` | `config.py` | Whether to attempt one stricter-prompt regeneration on faithfulness failure, or fall back immediately |
| `guardrail_max_regeneration_attempts` | `config.py` | How many regeneration attempts (default 1) before falling back to the refusal message |

Full env var reference is in `.env.example`.

## Known caveats

- **Small calibration dataset.** 30 in-domain (`qa_dataset.jsonl`) + 18
  adversarial queries, and the faithfulness calibration set is smaller
  still. The calibrated defaults are a defensible, evidence-based starting
  point, not a statistically bulletproof number — re-run
  `09_guardrail_pipeline_calibration.ipynb` if the knowledge base or either
  dataset changes meaningfully. Same "hand-curate before trusting"
  philosophy PLAN.md applies to `qa_dataset.jsonl` itself.
- **Vectara's `hallucination_evaluation_model` doesn't load** on this
  project's `transformers` version (see STAGE2B_NOTES.md) — the fallback
  `cross-encoder/nli-deberta-v3-base` works well once citations are
  stripped from the answer first, but is a 3-way NLI classifier repurposed
  for this task, not a model purpose-built for hallucination detection.
  Worth revisiting if the `transformers`/Vectara compatibility issue gets
  resolved upstream.
- **`data/eval/adversarial_queries.jsonl` is hand-written and gitignored**
  (inherited from Stage 1/2's blanket `data/` rule) — unlike
  `qa_dataset.jsonl`, this one isn't regenerable from the knowledge base
  (there's no LLM call that could reconstruct "questions this knowledge
  base can't answer"), so losing it means re-writing it by hand. Worth
  revisiting the `.gitignore` rule if this repo is ever shared, same
  caveat already flagged for `.env.example` in STAGE1_NOTES.md.
- **The confidence gate's fused (no-rerank) score is a weak signal.**
  `QueryFusionRetriever`'s `relative_score` fusion compresses scores into a
  narrow band near the top regardless of true relevance (best achievable
  accuracy on this dataset: ~83%). The reranked score is much stronger
  (~94% accuracy) — if refusal accuracy matters more than the extra
  reranking latency/cost, enabling `rerank_enabled` is worth considering
  even for configurations where Stage 2's benchmark didn't otherwise
  favor it.

## Deferred to later stages

- **Stage 3 — MVP**: FastAPI backend, Streamlit chat frontend, and SQLite
  chat logging wrapping this stage's already-built, already-calibrated
  `rag.guardrails.pipeline.answer_query()` — no new guardrail logic there,
  just plumbing + persistence (`GuardrailResponse.to_log_dict()` is already
  shaped for the `guardrail_verdicts` table).
- Other extension points (vector DB swap, image captioning, MLflow
  experiment tracking) are listed in [PLAN.md](PLAN.md).
