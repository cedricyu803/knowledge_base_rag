# Stage 2b (Guardrail Pipeline) — Build Notes

Issues encountered during implementation, and the task log, as of this
session. See [PLAN.md](PLAN.md) for the overall architecture plan.

---

## Issues encountered

**1. Vectara's `hallucination_evaluation_model` doesn't load on this
environment's `transformers` version**
PLAN.md's original idea for the post-hoc faithfulness check was Vectara's
purpose-built hallucination-evaluation cross-encoder. Loading it directly
via `sentence_transformers.CrossEncoder(..., trust_remote_code=True)`
raised `AttributeError: 'HHEMv2ForSequenceClassification' object has no
attribute 'all_tied_weights_keys'` from deep inside `transformers`'
`_finalize_model_loading` -- a real version-skew incompatibility between
that model's custom remote code and the installed `transformers`, not a
usage mistake. Verified directly rather than assumed (per this project's
established practice — see STAGE2_NOTES.md's ragas API lesson). Resolved
by falling back to a standard NLI cross-encoder,
`cross-encoder/nli-deberta-v3-base` (`Settings.faithfulness_model`): scored
as premise=context, hypothesis=answer, faithfulness = P(entailment), with
`rag.guardrails.faithfulness_check._score_from_output` handling both this
3-way-softmax shape and a single-scalar shape (in case Vectara's model, or
another single-score hallucination model, is swapped back in later).

**2. A real, load-bearing bug: citations crater the faithfulness score**
Stage 1's `QA_TEMPLATE`/`REFINE_TEMPLATE` require every answer to end with
a citation, `(source_file, p.page_number)`. The first real end-to-end run
(`notebooks/08_faithfulness_check.ipynb`) showed a correct, well-grounded
real answer scoring `0.0013` faithfulness -- almost indistinguishable from
a deliberately fabricated answer against the same context (`0.0004`). Root
cause: the citation string is never literally present in the retrieved
context, so the NLI model reads it as an unsupported claim and drags the
whole answer's entailment score toward zero, regardless of whether the
actual content is faithful. Confirmed directly: the *same* answer scored
`0.998` with the citation stripped vs. `0.0003` with it left in. Left
unfixed, this guardrail would have refused or regenerated essentially
every real answer, faithful or not, since every real answer always carries
a citation. Fixed by stripping `(source_file, p.page_number)`-shaped
citations from the answer before scoring
(`rag.guardrails.faithfulness_check._strip_citations` /
`_CITATION_RE`), with a regression test
(`tests/test_faithfulness_check.py::test_grounded_answer_with_citation_still_scores_high`)
covering exactly this case.

**3. A wrong assumption about the reranker's score range, caught before it
shipped**
The initial design (and an early draft of `notebooks/07_confidence_gate.ipynb`)
assumed `SentenceTransformerRerank`'s cross-encoder score was raw,
unbounded logits (`confidence_threshold_rerank_on` was accordingly
defaulted to `-5.0`). The notebook's own printed output (scores like
`0.9796`, `0.018`, `1e-4`) contradicted that assumption on inspection.
Checked directly: `sentence_transformers.CrossEncoder` defaults to a
`Sigmoid()` activation for single-label rerankers (`num_labels=1`, which
`BAAI/bge-reranker-base` is), and `SentenceTransformerRerank.__init__`
doesn't override that default -- so the reranked score *is* bounded to
`[0, 1]`, same as the fused dense/BM25 `relative_score`. What actually
differs between the two guardrail-relevant scores is the *shape* of the
distribution, not the range: the fused score compresses everything into a
narrow band near the top (whatever wins position 1 of either component
retriever gets a floor near its fusion weight, ~0.5, regardless of true
relevance) while the reranker separates relevant/irrelevant much more
cleanly (observed: ~0.98 vs. ~0.0001 for an in-domain vs. out-of-domain
query). Corrected everywhere this assumption had already propagated:
`config.py`/`.env.example` comments and the `confidence_threshold_rerank_on`
default (`-5.0` -> `0.5` placeholder, then the real calibrated `0.0398`),
`app_dev.py`'s slider range (`-15..15` -> `0..1`), a test's docstring in
`tests/test_confidence_gate.py`, and notebook 07's narrative (rebuilt and
re-executed after the fix).

**4. The confidence gate's *initial* placeholder threshold was nearly
useless**
Before calibration, `confidence_threshold=0.15` was a guess. Running the
real sweep (`notebooks/07_confidence_gate.ipynb`,
`notebooks/09_guardrail_pipeline_calibration.ipynb`) showed the *fused,
no-rerank* score for adversarial (should-refuse) queries has a mean of
`~0.54` and a minimum of exactly `0.5` across the hand-written adversarial
set -- i.e. `0.15` would pass almost every should-refuse query. This isn't
a coding bug, it's `QueryFusionRetriever`'s `relative_score` fusion mode:
each retriever's own top hit gets normalised close to `1.0` before
weighted combination, so whatever lands in position 1 of *either* the
dense or BM25 retriever alone gets a floor near its fusion weight (`0.5`
each, at the default `hybrid_alpha=0.5`) regardless of relevance. Real
calibration (see issue-free item below) replaced the placeholder with
`0.5087` (no rerank, accuracy 0.833) and `0.0398` (rerank on, accuracy
0.938 -- confirming the reranked score is the much stronger signal).

**5. `jupyter nbconvert --execute` runs the kernel with cwd = the
notebook's own directory, not the project root**
Every relative path in `Settings` (`.env`, `data/storage`,
`knowledge_base`, `data/eval/...`) is resolved against the process's cwd at
call time. `jupyter nbconvert --to notebook --execute --inplace` starts
its kernel with cwd = the directory containing the `.ipynb` file
(`notebooks/`), not wherever the `nbconvert` command itself was invoked
from, and no `ExecutePreprocessor` trait in the installed version exposes
a way to override this. First symptom: `ValueError: No API key was
provided` from `GoogleGenAI` (pydantic-settings' `.env` lookup silently
found nothing at `notebooks/.env`). Fixed for the API key by loading
`.env` into the *process* environment (`python-dotenv.load_dotenv()`)
before launching `nbconvert` as a subprocess, since `os.environ` is read
regardless of cwd. Second, worse symptom: with the key issue papered over
but cwd still wrong, `get_or_build_index()` silently built and *persisted*
an empty (0-node) index at `notebooks/data/storage/` (since
`knowledge_base_dir` resolved to the nonexistent `notebooks/knowledge_base`),
which then blew up `BM25Okapi._initialize` with `ZeroDivisionError` on the
next cell. The stray `notebooks/data/` directory (confirmed untracked and
empty before deleting) was removed. Root-caused and fixed properly by
adding an idempotent cwd-guard as the first cell of all three new
notebooks (`if Path.cwd().name == "notebooks": os.chdir("..")`) -- matches
the spirit of `01_parsing_and_chunking.ipynb`'s existing ad hoc
`Path('..')` prefix for its PDF-listing cell, but applied once, up front,
so every subsequent cell's relative paths resolve correctly rather than
needing a `Path('..')` prefix scattered through every cell that touches
one.

**6. `matplotlib` added as a new dependency**
Not previously needed by any stage. Added specifically for
`notebooks/09_guardrail_pipeline_calibration.ipynb`'s score-distribution
plots (`requirements.txt`, Stage 2b section). A colorblind-safe two-color
pair (Okabe-Ito blue `#0072B2` / orange `#E69F00`) is used for the
should-answer/should-refuse series rather than matplotlib's default cycle.

---

## To-do list — Stage 2b (Guardrail Pipeline)

- [x] Extract `REFUSAL_MESSAGE` as a single source of truth
      (`generation/prompts.py`), reused by both the LLM-facing templates
      and the confidence gate's refusal path
- [x] Add `STRICT_QA_TEMPLATE`/`STRICT_REFINE_TEMPLATE` for the single
      regeneration attempt after a failed faithfulness check
- [x] Parameterize `generation/synthesizer.py`'s `build_synthesizer` with
      `text_qa_template`/`refine_template` (backward compatible defaults)
      so the guardrail pipeline can reuse it for the strict retry instead
      of duplicating synthesizer-assembly logic
- [x] Add `confidence_threshold` / `confidence_threshold_rerank_on` /
      `faithfulness_model` / `faithfulness_threshold` /
      `guardrail_regenerate_on_faithfulness_fail` /
      `guardrail_max_regeneration_attempts` to `config.py` + `.env.example`
- [x] Implement `rag/guardrails/types.py` (`GuardrailAction`,
      `ConfidenceGateVerdict`, `FaithfulnessVerdict`, `GuardrailResponse`
      with a `to_log_dict()` shaped for Stage 3's future SQLite
      `guardrail_verdicts` table)
- [x] Implement `rag/guardrails/confidence_gate.py` (`check_confidence`,
      pure) + `tests/test_confidence_gate.py` (7 tests, no model/API calls)
- [x] Implement `rag/guardrails/faithfulness_check.py`
      (`score_faithfulness`/`check_faithfulness`, real local cross-encoder)
      + `tests/test_faithfulness_check.py` (6 tests: citation-stripping
      unit tests, a real-model smoke test, and the citation regression
      test)
- [x] Implement `rag/guardrails/pipeline.py` (`answer_query`: gate ->
      generate -> verify -> regenerate-once -> accept/fallback, with
      `faithfulness_scorer`/`regenerate_fn` both injectable) +
      `tests/test_pipeline.py` (6 tests, stubbed engine + fake scorer/
      regenerate, no real model or LLM call)
- [x] Implement `rag/eval/adversarial_dataset.py` (18 hand-written
      out-of-domain/near-domain queries, `data/eval/adversarial_queries.jsonl`)
- [x] Implement `rag/eval/threshold_calibration.py` (`evaluate_threshold`/
      `sweep_thresholds`/`best_threshold`/`candidate_thresholds`, pure) +
      `tests/test_threshold_calibration.py` (11 tests, no model/API calls)
- [x] Wire an opt-in "Enable guardrail pipeline" toggle into `app_dev.py`
      (default off; shows gate/faithfulness verdicts + latencies next to
      the answer when on)
- [x] Write and execute `notebooks/07_confidence_gate.ipynb`,
      `08_faithfulness_check.ipynb`,
      `09_guardrail_pipeline_calibration.ipynb` end to end for real (not
      spot-checked) -- surfaced issues #2, #3, #5 above along the way
- [x] Run the real threshold calibration
      (`09_guardrail_pipeline_calibration.ipynb`) and update
      `config.py`/`.env.example` defaults with the results
      (`confidence_threshold=0.5087`, `confidence_threshold_rerank_on=0.0398`,
      `faithfulness_threshold=0.0845`)
- [x] `pytest tests/` — 40 tests pass (confidence gate, faithfulness
      check, pipeline, threshold calibration, plus Stage 2's existing
      retrieval-metrics tests)
- [x] Manual end-to-end run of `answer_query()` against the live
      Gemini-backed query engine (in-domain, adversarial, and a
      deliberately forced regeneration) -- see notebook 09
- [ ] Hand-curate/expand `data/eval/adversarial_queries.jsonl` over time as
      more real near-domain edge cases are found (18 queries is a
      reasonable start, not exhaustive)
- [ ] Stage 3: wire `GuardrailResponse.to_log_dict()` into the SQLite
      `guardrail_verdicts` table, and re-run the calibration notebook
      periodically as real usage data accumulates
