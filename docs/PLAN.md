# Pedagogical RAG Build Plan (LlamaIndex + FastAPI + Streamlit)

## Context

This is a greenfield repo (`knowledge_base_rag`) containing only a `knowledge_base/` folder of PDFs (mixed text, tables, images — content treated as opaque/unknown per user instruction) and a `GEMINI_API_KEY` already set in `.env`. The goal is not just a working RAG but a demonstrable, benchmarked, anti-hallucination-hardened one, built in four stages: **Dev RAG → Benchmarking suite → Guardrail pipeline → MVP (API + frontend + logging)**. The user knows FastAPI/Streamlit already and has used LlamaIndex before but wants a refresher on which components/parameters actually matter, with emphasis on *why* each choice affects grounding/hallucination — so each stage below calls out the concepts before the file list.

The guardrail pipeline was originally folded into Stage 3/MVP, but is pulled out into its own stage — **Stage 2b** — so it can be built and tested standalone against Stage 1's `query_engine` before the FastAPI/Streamlit/SQLite work exists to wrap it in. Stage 3 keeps its number and now covers only the API/frontend/logging shell around the guardrail pipeline Stage 2b produces.

Confirmed decisions (via user Q&A):
- **Parser**: Docling (pure-Python, no poppler/tesseract system deps — matters on Windows; strong table structure + figure extraction; native LlamaIndex reader).
- **Eval**: Build LlamaIndex-native evaluators first (to see the LLM-as-judge mechanics), then cross-check with RAGAS.
- **Guardrails**: Custom lightweight pipeline (confidence gate + forced citations + post-hoc faithfulness check), not a framework like NeMo Guardrails/Guardrails AI — maximizes transparency of the mechanism.
- **LLM**: Gemini by default (key already present), via `llama-index-llms-google-genai`, but built behind LlamaIndex's `Settings.llm` abstraction so swapping to OpenAI/Claude later is a config change, not a rewrite.
- **Embeddings/reranker**: open-source/local only (HuggingFace models), since only the LLM call is a paid API.
- **Vector store**: LlamaIndex's in-memory `SimpleVectorStore` (persisted to disk as JSON) for now — deliberately behind the same `StorageContext` abstraction so swapping to Qdrant/Chroma later needs no retrieval/query code changes.

---

## Repo structure

```
knowledge_base_rag/
  knowledge_base/                     # existing PDFs (untouched)
  data/
    storage/                          # persisted LlamaIndex StorageContext (docstore, index store, in-memory vector store JSON)
    eval/
      qa_dataset.jsonl                # labelled (query -> relevant node ids / gold answer) eval set
      adversarial_queries.jsonl       # hand-written out-of-domain/unanswerable queries (Stage 2b)
      results/                        # one file per benchmark run/config sweep
  src/
    rag/
      config.py                      # pydantic-settings: provider, embedding model, chunk params, thresholds — single source of truth
      ingestion/
        parser.py                    # Docling -> LlamaIndex Documents, preserving page/section/element-type metadata
        chunking.py                  # node parsers: sentence-based default, table nodes kept whole
        pipeline.py                  # load -> parse -> chunk -> embed -> persist StorageContext
      retrieval/
        hybrid.py                    # VectorIndexRetriever + BM25Retriever -> QueryFusionRetriever (RRF)
        rerank.py                    # optional SentenceTransformerRerank postprocessor
      generation/
        prompts.py                   # system prompt: cite-or-refuse instructions + stricter regeneration templates (Stage 2b)
        synthesizer.py                # response_mode wrapper (compact default), parameterized by prompt template (Stage 2b)
      guardrails/                     # Stage 2b
        types.py                      # GuardrailResponse / ConfidenceGateVerdict / FaithfulnessVerdict dataclasses
        confidence_gate.py            # pre-generation: refuse if top retrieval score < threshold
        faithfulness_check.py         # post-generation: NLI/hallucination cross-encoder grounding score
        pipeline.py                    # orchestrates gate -> generate -> verify -> regenerate-once -> accept/fallback
      query_engine.py                 # wires retriever + postprocessors + synthesizer into one callable (unchanged by
                                       # Stage 2b -- guardrails/pipeline.py calls its .retrieve()/.synthesize() directly)
      eval/                            # note: nested under rag/, imported as rag.eval.*
        retrieval_metrics.py           # hand-implemented Hit Rate/MRR/Recall@k/Precision@k/NDCG@k (+ cross-check vs LlamaIndex's RetrieverEvaluator)
        generation_metrics.py           # LlamaIndex evaluators (Faithfulness/Relevancy/Correctness) + RAGAS wrappers
        dataset_gen.py                  # LLM-assisted QA pair generation from nodes + manual curation helper
        adversarial_dataset.py          # Stage 2b: hand-written out-of-domain/unanswerable queries for threshold calibration
        threshold_calibration.py        # Stage 2b: sweep candidate thresholds against (score, should_pass) pairs
        run_benchmark.py                # sweeps configs from config.py across the labelled set, writes comparison table
    api/
      main.py                        # FastAPI: /chat, /sessions, /health
      schemas.py
      db.py                          # SQLite via SQLModel: sessions, messages, retrieved sources, guardrail verdicts
    app_dev.py                        # Streamlit dev/tuning UI (Stage 1): live sliders over chunk_size/top_k/alpha/rerank/response_mode
    app_chat.py                       # Streamlit MVP chat frontend (Stage 3), talks to FastAPI
  notebooks/
    01_explore_parsing.ipynb          # optional notebook alternative for Stage 1 iteration
  tests/
  .env.example
  requirements.txt (or pyproject.toml)
```

---

## Stage 1 — Dev RAG

**Ingestion (`ingestion/parser.py`, `chunking.py`)**
- Docling's `DocumentConverter` parses each PDF into a structured document with typed elements (text, table, picture) plus page numbers and headings; tables come out as markdown/HTML, preserving cell structure instead of flattening to word-soup.
- Wrap into LlamaIndex `Document`/`TextNode` objects, attaching metadata: `source_file`, `page_number`, `element_type`, `section`. This metadata is the substrate for citations in Stage 3 — not optional bookkeeping.
- Chunking: `SentenceSplitter` for prose (`chunk_size`, `chunk_overlap` as the key tunables); table elements are kept as single nodes (not split) so a table's structure survives retrieval intact.
- Pictures: captured as elements with page/caption metadata; full image understanding (e.g., Gemini vision captioning) is flagged as an easy Stage-1 extension, not required for MVP.

**Indexing**
- `VectorStoreIndex` over the nodes using `SimpleVectorStore` (in-memory), embeddings via `HuggingFaceEmbedding` (e.g., `BAAI/bge-small-en-v1.5`, mind its 512-token max sequence length relative to `chunk_size`). Persist via `StorageContext.persist()` so re-indexing on every run isn't required.

**Hybrid retrieval (`retrieval/hybrid.py`)**
- Dense: `VectorIndexRetriever`. Sparse: `BM25Retriever` over the same node collection. Combine with `QueryFusionRetriever` (reciprocal rank fusion); its fusion weighting is the key parameter to expose since table/keyword-heavy queries lean sparse and conceptual queries lean dense.
- Optional reranker: a cross-encoder (`SentenceTransformerRerank`) as a node postprocessor — a good on/off toggle to benchmark in Stage 2.

**Generation**
- `response_mode` (`compact` default vs `refine`/`tree_summarize`) is called out explicitly: `refine` iterates and can compound drift across chunks, `compact` is the safer default for grounded QA.

**Dev interface (`app_dev.py`)**
- Streamlit page with live sliders/toggles for `chunk_size`, `top_k`, hybrid fusion weight, rerank on/off, `response_mode`, showing retrieved nodes + final answer side by side for fast qualitative iteration. (Notebook alternative provided but Streamlit is primary since the user already knows it.)

---

## Stage 2 — Benchmarking suite

**Labelled eval set (`rag/eval/dataset_gen.py`)**
- Bootstrap via LLM-generated (query → source node) pairs from the indexed nodes, then hand-curate/trim a trusted subset — auto-generated pairs alone aren't a trustworthy gold set. Store as `data/eval/qa_dataset.jsonl` (query, relevant node/page ids, optional gold answer).

**Retrieval metrics (`rag/eval/retrieval_metrics.py`)**
- Hand-implement Hit Rate, MRR, Recall@k, Precision@k, NDCG@k against the labelled set (pedagogically worthwhile — these are simple formulas), then cross-check against LlamaIndex's built-in `RetrieverEvaluator` for the same numbers.

**Generation metrics (`rag/eval/generation_metrics.py`)**
- LlamaIndex evaluators first: `FaithfulnessEvaluator` (is the answer entailed by retrieved context — the core anti-hallucination signal), `RelevancyEvaluator`, `CorrectnessEvaluator` (needs gold answers). Then run the same outputs through RAGAS (`faithfulness`, `answer_relevancy`, `context_precision`/`recall`) as an independent cross-check — different prompting/methodology, good sanity check on whether "faithfulness" numbers agree.

**Benchmark runner (`rag/eval/run_benchmark.py`)**
- Sweeps configs (chunk_size, top_k, hybrid alpha, rerank on/off, response_mode) from `rag/config.py` across the same labelled set, writing one result file per config to `data/eval/results/` plus a comparison table. This sweep-and-compare loop is the actual evidence of tuning, not just a single number.

---

## Stage 2b — Guardrail pipeline (`rag.guardrails` submodule)

A new submodule of the existing `rag` package (`rag/guardrails/`, alongside `rag/ingestion/`, `rag/retrieval/`, `rag/generation/` — see repo structure above), not a separate top-level package. It's built and tested directly against Stage 1's `query_engine` (via notebooks/`app_dev.py`), with no dependency on Stage 3's FastAPI/Streamlit/SQLite — the point is to have a working, calibrated `rag.guardrails.pipeline.answer_query()` callable *before* wrapping it in an API.

**Key architectural fact**: `RetrieverQueryEngine` (what `build_query_engine` returns) already exposes `.retrieve(query_bundle)` (retrieval + reranker postprocessing, no LLM call) and `.synthesize(query_bundle, nodes)` (LLM call) as separate public methods — `.query()` just chains them. The guardrail pipeline calls these two directly instead of `.query()`, so the confidence gate can inspect scores and skip the LLM call entirely on refusal, with zero changes needed to `query_engine.py`/`retrieval/hybrid.py`.

**Guardrail pipeline (`guardrails/pipeline.py`)** — `answer_query(query_engine, query, settings)` runs on every query, in order:
1. **Confidence gate** (`confidence_gate.py`): `query_engine.retrieve(...)` first; if the top retrieved score is below a tuned threshold, return the refusal message immediately — no LLM call made at all. Threshold is calibrated per `rerank_enabled` state, since `SentenceTransformerRerank`'s raw cross-encoder score is not bounded to [0, 1] the way the fused dense/BM25 score is (`confidence_threshold` vs `confidence_threshold_rerank_on` in `config.py`).
2. **Grounded generation** (`generation/prompts.py`, already built in Stage 1): cite-or-refuse `QA_TEMPLATE`/`REFINE_TEMPLATE`, only reached if the gate passes.
3. **Post-hoc faithfulness check** (`faithfulness_check.py`): score the generated answer against the retrieved context with a small open-source hallucination/NLI cross-encoder (`sentence-transformers`'s `CrossEncoder`, e.g. Vectara's hallucination-evaluation model — verify its actual loading/score-direction API against the installed package rather than assuming, per Stage 2's ragas-API lesson) — a cheap per-turn hot-path check, distinct from the heavier LLM-judge `FaithfulnessEvaluator` already used offline in Stage 2. Below `faithfulness_threshold`, retry once with a stricter regeneration prompt (`STRICT_QA_TEMPLATE`/`STRICT_REFINE_TEMPLATE`, new templates in `prompts.py`, same nodes reused — no re-retrieval); if the retry still fails, fall back to the refusal message instead of the unverified answer (`guardrail_max_regeneration_attempts`, default 1).

**Result shape (`rag/guardrails/types.py`)**: `GuardrailResponse` (action, answer, source_nodes, gate_verdict, faithfulness_verdicts per attempt, latencies) is designed so Stage 3's SQLite `guardrail_verdicts` row can be built directly from its `to_log_dict()` — no redesign needed when Stage 3 adds logging.

**Threshold calibration**: `qa_dataset.jsonl` (Stage 2) only has in-domain, answerable queries — it can calibrate "should this be enough to answer" but not "should this be refused", so a new small **hand-written** (not LLM-generated) `data/eval/adversarial_queries.jsonl` of out-of-domain/unanswerable queries is added specifically for this. A new notebook (`07_guardrail_calibration.ipynb`) runs both sets through `.retrieve()` (once with `rerank_enabled=False`, once `True`), collects top-score distributions, and sweeps `confidence_threshold`/`confidence_threshold_rerank_on` via `rag/eval/threshold_calibration.py`'s pure `sweep_thresholds`/`best_threshold` helpers to find the value that best separates "should answer" from "should refuse". `faithfulness_threshold` is calibrated similarly, offline, without new LLM calls (mismatch `qa_dataset.jsonl` gold answers against a *different* query's context to synthesize cheap "unfaithful" pairs).

**Dev app toggle (`app_dev.py`)**: an opt-in "Enable guardrail pipeline" checkbox (default off, existing Stage 1 workflow untouched) that runs `answer_query()` instead of `.query()` and displays the gate/faithfulness verdicts next to the answer — the fastest feedback loop for eyeballing threshold changes beyond the static calibration notebook.

**Testing**: confidence-gate logic and threshold-sweep logic are pure functions, unit-tested with hand-built scores/labels, no model or API calls. The faithfulness cross-encoder gets one real (unmocked, free, local) smoke test asserting relative score ordering on a clearly-grounded vs. clearly-unfaithful pair. The pipeline's branching (gate-refuses / passes-first-try / regenerates-then-passes / regenerates-then-falls-back) is tested against a stub query engine and an injected fake scorer — no real LLM call needed to test control flow. A single real, ad hoc (not automated) run against the live Gemini-backed query engine confirms the regeneration path actually helps on a deliberately borderline query.

---

## Stage 3 — MVP: FastAPI + Streamlit + logging

Wraps Stage 2b's already-built, already-calibrated `rag.guardrails.pipeline.answer_query()` in an API and chat frontend — no new guardrail logic here, just plumbing + persistence.

**Logging (`api/db.py`)**
- SQLite via SQLModel: `sessions`, `messages` (question, answer, retrieved source ids, latencies), `guardrail_verdicts` (gate/faithfulness scores, pass/fail — built directly from Stage 2b's `GuardrailResponse.to_log_dict()`). This log is also the mechanism to grow Stage 2's labelled eval set over time from real usage.

**FastAPI (`api/main.py`)**: `/chat` (calls `answer_query()`), `/sessions` (history), `/health`.

**Streamlit (`app_chat.py`)**: chat UI calling the FastAPI backend, displaying cited sources and a visible "insufficient evidence" state when the confidence gate trips (surfacing the guardrail, not hiding it).

---

## Key dependencies (all open-source except the LLM API call)

`llama-index-core`, `llama-index-llms-google-genai`, `llama-index-embeddings-huggingface`, `llama-index-retrievers-bm25`, `docling` (+ `llama-index-readers-docling` if the integration fits, else a thin custom reader), `sentence-transformers` (embeddings + reranker + Stage 2b's hallucination cross-encoder — no new package expected), `ragas`, `fastapi`, `uvicorn`, `streamlit`, `sqlmodel`, `pydantic-settings`.

## Extension points (explicitly deferred, not built now)
- Swap `SimpleVectorStore` for Qdrant/Chroma/Weaviate — no retrieval code changes needed since it's behind `StorageContext`.
- Image/figure understanding via Gemini vision captioning of Docling-extracted picture elements.
- Experiment tracking via MLflow instead of flat result files, if the benchmark sweep grows unwieldy.
- Swap the custom guardrail pipeline for NeMo Guardrails/Guardrails AI once the from-scratch mechanics are understood.

## Verification approach
- Stage 1: qualitative check in `app_dev.py` — run a handful of known questions (some requiring table lookup, some prose) and confirm retrieved nodes are relevant and citations map to real pages.
- Stage 2: `run_benchmark.py` produces a comparison table across configs; sanity-check that the chosen "best" config actually reflects the highest faithfulness/recall tradeoff rather than an artifact of the labelled set.
- Stage 2b: unit tests for the pure gate/threshold-sweep logic and pipeline branching (stubbed engine, no LLM calls); one real smoke test for the faithfulness cross-encoder; `07_guardrail_calibration.ipynb` confirms the chosen thresholds actually separate the adversarial set from the in-domain set rather than being arbitrary; one manual, ad hoc run against the live Gemini-backed engine on a deliberately borderline query to confirm the regeneration path helps.
- Stage 3: exercise `/chat` end-to-end via FastAPI's automatic docs (`/docs`) and the Streamlit UI, including an adversarial "ask something not in the knowledge base" case to confirm the confidence gate refuses instead of hallucinating; inspect SQLite logs to confirm guardrail verdicts are recorded.

---

## Open item flagged before implementation starts

The project's `.venv` is Python 3.14.6, which is very new — compiled-dependency wheels (torch, onnxruntime, docling's PDF backend) can lag behind a new Python release by months. A partial check showed `torch` already has a `cp314` Windows wheel, which is a good sign, but `docling`, `sentence-transformers`, `onnxruntime`, and the `llama-index-*` packages were not yet checked. Worth verifying wheel availability for the full dependency list before Stage 1 setup, to avoid debugging environment/build issues mid-implementation (or falling back to a slightly older Python in the venv if key packages don't yet publish 3.14 wheels).