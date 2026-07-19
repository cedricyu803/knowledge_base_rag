# Stage 2 (Benchmarking Suite) — Build Notes

Issues encountered during install/build, and the current to-do list, as of
this session. See [PLAN.md](PLAN.md) for the overall architecture plan.

---

## Issues encountered

**1. `llama-index-finetuning`'s QA-generation utility was too heavy for
what it does**
The obvious way to build a labelled (query -> relevant node id) set is
LlamaIndex's own `generate_question_context_pairs` /
`EmbeddingQAFinetuneDataset`, but those live in the separate
`llama-index-finetuning` package. `pip install --dry-run
llama-index-finetuning` showed it drags in ~20 unrelated packages
(azure-identity, mistralai, cohere, openai, llms-azure-openai...) purely
for a one-function utility. Checked `RetrieverEvaluator.evaluate()`'s
actual signature first — it just takes a plain query string + a list of
expected node ids, no special dataset class required — so, consistent
with Stage 1's precedent (hand-rolled BM25 instead of the heavy
`llama-index-retrievers-bm25`), `rag/eval/dataset_gen.py` hand-rolls QA
generation directly against `Settings.llm` instead. No new llama-index
package needed.

**2. `ragas` needs a compiled dependency with no Python 3.14 Windows wheel
yet**
`ragas>=0.3.3` (including the latest, 0.4.3) hard-depends on
`scikit-network`, which only publishes wheels up to `cp313` — installing
on this Python 3.14 venv tried to build it from source and failed with
`error: Microsoft Visual C++ 14.0 or greater is required`. Resolved (per
user's choice) by installing the Microsoft C++ Build Tools ("Desktop
development with C++" workload), after which `pip install ragas>=0.4.3`
built and installed cleanly. `requirements.txt` documents the prerequisite
inline so a future clone doesn't hit the same wall unprepared.

**3. (Dead end while diagnosing #2) `ragas==0.3.2` pinned to dodge
`scikit-network` hit a *different* break**
Before settling on the Build Tools fix, `ragas==0.3.2` (the last release
before `scikit-network` became a dependency) was tried as a workaround.
It imports `langchain_community.chat_models.vertexai.ChatVertexAI`
unconditionally at package-import time, but pip resolved the *latest*
`langchain-community` (0.4.2) by default, which has since removed that
submodule (`ModuleNotFoundError`) — a version-skew break between an old
`ragas` release and a new, unpinned transitive dependency. Pinning
`langchain-community<0.4` alongside it did resolve `import ragas`
correctly, but this whole path was abandoned once the Build Tools fix let
the actually-current `ragas>=0.4.3` install directly — no version pinning
or langchain-community workaround needed after that.

**4. A real, unresolved ipykernel/Windows/`aiohttp` async incompatibility
in notebook `06`**
`FaithfulnessEvaluator`/`RelevancyEvaluator`/`CorrectnessEvaluator` (and
RAGAS's own `evaluate()`) call the Gemini client's *async* path
internally, which goes through `aiohttp`. Under ipykernel on this Windows
setup (`ProactorEventLoop` bolted onto a tornado selector thread for zmq —
see the kernel startup warning), the very first such call raises
`RuntimeError: Timeout should be used inside a task` from inside
`aiohttp`'s connector (`asyncio.timeout()` finds `asyncio.current_task()
is None`). Tried three independent fixes — `nest_asyncio.apply()` +
`WindowsSelectorEventLoopPolicy`, native top-level `await` instead of the
sync `.evaluate()` wrapper, and a fresh (non-shared) `GoogleGenAI` client
instance — all hit the same underlying failure. The exact same calls
succeed every time in a plain script with no ipykernel involved (see the
`rag/eval/generation_metrics.py` smoke test in this session, and
`rag/eval/run_benchmark.py --include-generation`), which places this squarely
as an ipykernel-on-Windows environment limitation, not a bug in this
project's code. **Not fixed** — notebook `06`'s LLM-judge cells catch the
specific `RuntimeError` and print the equivalent `python -m
rag.eval.run_benchmark` command to run instead, rather than crashing or
silently showing wrong numbers. RAGAS's own executor swallows the same
failure per-job internally (returns `NaN` instead of raising), so that
cell separately detects and reports all-`NaN` results rather than
displaying them as if they were real scores.

**5. Two real bugs surfaced only by running the actual full sweep**
Smoke tests used small, hand-built configs and never exercised
`run_benchmark.py`'s CLI/grid path end-to-end, which is exactly where
these hid:
- `GENERATION_GRID` originally listed `response_mode` as plain strings
  (`"compact"`/`"refine"`). `Settings.model_copy(update=...)` sets fields
  directly without pydantic's usual validation/coercion (unlike the
  constructor), so `cfg.response_mode` stayed a raw `str` instead of a
  `ResponseMode`, and `build_synthesizer`'s `response_mode.value` call
  raised `AttributeError: 'str' object has no attribute 'value'`. Fixed by
  putting `ResponseMode.COMPACT`/`ResponseMode.REFINE` enum members
  directly in the grid, and added a `_plain()` helper so the enum's
  qualified `__str__` ("ResponseMode.COMPACT") doesn't leak into config
  ids/filenames/CSV columns either.
- `--include-generation` was wired as `action="store_false"` — inverted:
  it defaulted to `True` (the expensive generation sweep ran even without
  the flag) and passing the flag actually disabled it. Fixed to
  `store_true`. Neither of these surfaced in this session's smoke tests
  because they used small hand-built configs, not the real CLI/grid path
  — a reminder that "the wiring works" and "the wiring works when driven
  from the actual entry point" are different claims.

**6. Gemini free-tier rate limit (`429 RESOURCE_EXHAUSTED`) during the
real generation sweep**
`evaluate_faithfulness_relevancy`/`evaluate_correctness` fire 2-3 LLM
calls per QA row (query + judge calls) back to back with no throttling,
and `ragas`'s own executor defaults to 16 concurrent async calls on top of
that — both blow past the free tier's per-minute quota once a real
(non-toy) QA set and sweep are involved. Fixed with a new
`eval_llm_request_delay_seconds` setting (`config.py`/`.env.example`,
default 2.0s), a `_throttle()` helper called after every LLM-invoking step
in `generation_metrics.py`'s per-query loops, and `run_config=
RunConfig(max_workers=1)` passed to ragas's `evaluate()` to serialize its
internal batch instead of firing it all at once. Set the delay to `0` to
disable if your quota tier can handle the burst.

---

## To-do list — Stage 2 (Benchmarking Suite)

- [x] Verify `llama_index.core.evaluation` already ships
      `RetrieverEvaluator` / `FaithfulnessEvaluator` /
      `RelevancyEvaluator` / `CorrectnessEvaluator`, and that
      `METRIC_REGISTRY` covers hit_rate/mrr/precision/recall/ndcg — no new
      llama-index packages needed for those.
- [x] Add `eval_dataset_path` / `eval_results_dir` / `eval_sample_size` /
      `eval_seed` to `config.py` and `.env.example`
- [x] Implement `rag/eval/dataset_gen.py` (seeded node sampling excluding
      picture nodes, one-LLM-call-per-node JSON question+answer
      generation with per-node error resilience, jsonl persistence for
      easy hand-curation)
- [x] Implement `rag/eval/retrieval_metrics.py` (hand-rolled Hit Rate/MRR/
      Recall@k/Precision@k/NDCG@k + `RetrieverEvaluator` cross-check,
      matched to the same implicit `k` = however many nodes were
      retrieved)
- [x] Implement `rag/eval/generation_metrics.py` (LlamaIndex Faithfulness/
      Relevancy/Correctness evaluators + lazy-imported RAGAS cross-check
      via its LlamaIndex LLM/embeddings wrappers)
- [x] Install `ragas` (resolved the `scikit-network`/MSVC Build Tools
      blocker — see issue #2/#3 above) and verify its 0.4.3 API
      (`LlamaIndexLLMWrapper`, `LlamaIndexEmbeddingsWrapper`,
      `SingleTurnSample`, `evaluate()`) against the installed package
      directly rather than assuming from memory
- [x] Implement `rag/eval/run_benchmark.py`: retrieval sweep (`top_k` x
      `hybrid_alpha` x `rerank_enabled`, always, no LLM calls) +
      generation sweep (`rerank_enabled` x `response_mode`,
      `--include-generation`, opt-in) + optional `--sweep-chunking`;
      reuses `rag.query_engine.build_query_engine` /
      `rag.retrieval.hybrid.build_hybrid_retriever` directly rather than
      re-deriving retrieval/generation assembly
- [x] Write `tests/test_retrieval_metrics.py` (pure-math unit tests, no
      API calls) — all 10 pass
- [x] Smoke test end-to-end: `dataset_gen` on 5 sampled nodes, hand-rolled
      vs `RetrieverEvaluator` cross-check (numbers matched exactly),
      `evaluate_faithfulness_relevancy`/`evaluate_correctness`/
      `evaluate_ragas` on 2 queries (all succeeded in a plain script), and
      a full `run_benchmark.py` retrieval sweep (18 configs, hand-rolled
      and LlamaIndex numbers agreed on every config)
- [x] Write notebooks `04_eval_dataset_generation`,
      `05_retrieval_metrics`, `06_generation_metrics_and_benchmark` and
      execute all three top-to-bottom for real (not just spot-checked) —
      surfaced and worked around the ipykernel/`aiohttp` issue (#4 above)
      along the way
- [x] Write `docs/STAGE2_README.md` / `docs/STAGE2_NOTES.md`
- [x] User ran the real `run_benchmark.py --include-generation
      --include-ragas` against their own Gemini quota — surfaced and
      fixed issue #5 (the `response_mode` coercion crash and the inverted
      `--include-generation` flag) and issue #6 (the `429
      RESOURCE_EXHAUSTED` rate limit)
- [ ] Re-run the full sweep end-to-end now that #5/#6 are fixed, and
      confirm it completes clean with the throttling in place
- [ ] Once a full sweep has run clean: hand-curate `qa_dataset.jsonl` down to
      a trusted subset (per PLAN.md, auto-generated pairs alone aren't a
      trustworthy gold set) and use the retrieval-metric results to
      calibrate Stage 3's confidence-gate threshold
