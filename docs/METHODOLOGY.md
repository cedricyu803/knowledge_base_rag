# RAG Methodology — Design, Evaluation, Tuning, and Guardrails

Status: covers Stages 1, 2, and 2b (parsing → generation, benchmarking,
guardrails). Stage 3 (API/frontend/logging) is plumbing around this
methodology, not new methodology, so it's out of scope here. See
[PLAN.md](PLAN.md) for the stage-by-stage build log and
[STAGE1_README.md](STAGE1_README.md) / [STAGE2_README.md](STAGE2_README.md) /
[STAGE2B_README.md](STAGE2B_README.md) for the implementation-level detail
this document sits above.

## Who this is for

Two audiences, on purpose:

1. **A data scientist new to RAG** who needs to understand *why* each
   component exists, what it's actually doing under the hood, which knobs
   matter, and how to build/tune/defend one of these systems themselves.
2. **The same data scientist, later, explaining this system to a
   non-technical stakeholder** (a product owner, a domain expert, a
   compliance reviewer). Each section below ends with a short **"In plain
   English"** callout — this is deliberately the language to reuse in that
   conversation, not a dumbed-down aside.

Unfamiliar terms are marked *(see Glossary)* on first use; the
[Glossary](#glossary) at the end defines all of them in one place.

---

## 1. The big picture

RAG (*Retrieval-Augmented Generation*) answers questions by first
**retrieving** relevant snippets from a private knowledge base, then asking
an LLM *(see Glossary)* to **generate** an answer using only those snippets
— instead of relying on what the LLM memorized during training. This
matters for two reasons: the knowledge base can be updated without
retraining anything, and (if done carefully) the answer can be traced back
to a specific source, which is what makes hallucination detectable and
preventable rather than just "hopefully rare."

This project's pipeline, end to end:

```
PDFs
  → PARSE       Docling: PDF → typed elements (text/table/picture/heading)
                 + page/section metadata
  → CHUNK       prose split into overlapping windows; tables/pictures kept whole
  → EMBED/INDEX  each chunk → a vector; vectors stored in a searchable index
  → RETRIEVE    query → top-k candidate chunks, via dense + keyword search fused
  → RERANK       (optional) a slower, more accurate model re-scores the candidates
  → GENERATE     LLM writes an answer using ONLY the retrieved chunks, with citations
  → GUARDRAILS   before + after generation: refuse rather than guess when evidence
                 is weak or the answer doesn't actually match its sources
```

Every stage after parsing operates on **nodes** *(see Glossary)* —
LlamaIndex's unit of retrievable content, one per chunk, carrying both text
and metadata (`source_file`, `page_number`, `section`, `element_type`).
That metadata is not decoration: it's what makes citations, the confidence
gate, and eventual logging all possible without re-deriving provenance
later.

**In plain English:** think of it as an open-book exam. The "book" is your
document set. Retrieval is the process of flipping to the right pages
before answering. Generation is writing the answer using only those pages,
citing where each fact came from. Guardrails are the rule "if you can't
find a supporting page, say 'I don't know' instead of making something up."

---

## 2. RAG design: component by component

### 2.1 Parsing

**Function.** Converts raw PDFs into structured, typed content instead of a
single flat text blob. This project uses **Docling**
(`docling.document_converter.DocumentConverter`), which runs layout
detection and table-structure recognition on each page and returns a tree
of typed items — paragraphs, section headers, tables, pictures/captions —
each carrying its page number. The alternative (a plain text extractor like
PyPDF2) would flatten a table into a word-soup of numbers with no column
alignment, which is unusable for anything precise. Tables come out as
Markdown, preserving row/column structure.

Each element is wrapped with metadata that survives all the way to the
final answer's citation: `source_file`, `page_number`, `section`,
`element_type`.

| Parameter | Where | What it controls |
|---|---|---|
| `do_ocr` | `PdfPipelineOptions` in `ingestion/parser.py` | Whether Docling runs OCR on pages. Set `False` here because the knowledge base PDFs already carry a real text layer — OCR would be pure overhead (and its default engine tries to download models from a host that isn't always reachable). Flip to `True` for scanned/image-only PDFs. |
| Model choice | fixed | Docling's own layout/table-structure models (not separately configurable in this project — Docling ships them as part of the package, downloaded once and cached). |

**In plain English:** this step is "reading the PDF properly" — keeping
tables as tables and remembering which page everything came from, instead
of just scraping out the words.

### 2.2 Chunking

**Function.** Splits parsed content into **nodes** small enough to embed
and retrieve individually, but large enough to still make sense on their
own. Prose and tables/pictures are deliberately chunked *differently*:

- **Prose** is split with LlamaIndex's `SentenceSplitter`, which breaks at
  sentence boundaries (never mid-sentence) and lets consecutive chunks
  overlap slightly so a fact sitting right at a chunk boundary doesn't get
  orphaned.
- **Tables and pictures are never split** — each becomes exactly one node.
  A table split across two chunks would retrieve a headerless fragment of
  rows with no way to know what the columns mean, which throws away
  everything the layout-aware parsing step just bought.

| Parameter | Where | What it controls | Typical range / default |
|---|---|---|---|
| `chunk_size` | `config.py` | Max tokens per prose chunk. Smaller chunks → more precise retrieval (less irrelevant text riding along) but more chunks to search and less surrounding context for the LLM to reason with. Larger chunks → more context per chunk but coarser retrieval and a higher chance of pulling in irrelevant text alongside the relevant sentence. | `512` (default) |
| `chunk_overlap` | `config.py` | Tokens shared between consecutive chunks, so a sentence near a boundary isn't split away from its context. | `50` (default) |

Changing `chunk_size`/`chunk_overlap` requires a full re-parse (chunking
happens once, at index-build time, not per query) — this is the one
parameter pair that isn't a cheap runtime toggle.

**In plain English:** think of index cards. Each card needs to be big
enough to contain a complete thought, but small enough that a search
through the card box actually finds the right card instead of a card that
also happens to mention forty other things.

### 2.3 Embedding & indexing

**Function.** Each node's text is converted into a vector (a list of
numbers) by an **embedding model**, such that semantically similar text
produces nearby vectors. All vectors are stored in a **vector index**
(`VectorStoreIndex`) enabling fast "find the k nearest vectors to this
query's vector" search — this is what "dense retrieval" (§2.4) actually
does mechanically.

| Parameter | Where | What it controls | This project's choice |
|---|---|---|---|
| `embedding_model` | `config.py` | Which embedding model turns text into vectors. Deliberately open-source/local (HuggingFace) — the only paid API call in this pipeline is the LLM itself. | `BAAI/bge-small-en-v1.5` — small, fast, strong for its size; **mind its 512-token max input length relative to `chunk_size`**, since text beyond that gets silently truncated before embedding. |
| Vector store | `config.py` (`storage_dir`) | Where vectors + node data are persisted. | LlamaIndex's in-memory `SimpleVectorStore`, JSON-persisted to `data/storage/` — deliberately behind LlamaIndex's `StorageContext` abstraction so swapping in Qdrant/Chroma/Weaviate later needs zero retrieval-code changes. |

**In plain English:** this turns text into coordinates on a giant map,
where "close together" means "means something similar." Searching is then
just "which points on the map are closest to my question."

### 2.4 Retrieval

**Function.** Given a query, find the most relevant nodes. This project
uses **hybrid retrieval** — two different retrievers, fused:

- **Dense retriever**: embeds the query with the same embedding model,
  finds the nearest node vectors. Good at *conceptual* matches (e.g. "how
  do you graduate the thickness of a plate") even when the exact wording
  differs from the source text.
- **Sparse retriever (BM25)**: classic keyword/term-overlap search, no
  semantic understanding. Good at *exact* matches — a specific code, name,
  or number the embedding model may never have learned to represent well.
  Implemented by hand here (`rank_bm25.BM25Okapi` wrapped in a small custom
  LlamaIndex retriever) rather than via a packaged integration, both for
  transparency and because the packaged option pinned an unbuildable
  dependency on this project's Python version.

The two ranked lists are combined by `QueryFusionRetriever` in
`mode="relative_score"`: each retriever's own scores are normalized to
`[0, 1]` first, then combined by weight. This is more interpretable when
tuning than reciprocal-rank fusion (which only looks at rank position, not
score magnitude).

| Parameter | Where | What it controls | Default |
|---|---|---|---|
| `top_k` | `config.py` | How many nodes *each* retriever (dense, BM25) returns before fusion. | `5` |
| `hybrid_alpha` | `config.py` | Weight on the dense retriever in fusion; the sparse retriever gets `1 - hybrid_alpha`. `1.0` = pure dense (semantic only), `0.0` = pure sparse (keyword only). Table/keyword-heavy queries tend to want more weight on sparse; conceptual queries want more weight on dense. | `0.5` |
| `num_queries` | fixed in `retrieval/hybrid.py` | `QueryFusionRetriever` can optionally rewrite/expand the query into several variants via an extra LLM call before retrieving. Set to `1` deliberately — a plain fusion of two retrievers, no extra LLM call per query. | `1` |

**In plain English:** one search engine that's good at "the gist of what
you meant" and one that's good at "the exact words you used," run
together and blended — because relying on only one misses queries the
other would have caught.

### 2.5 Reranking

**Function.** An optional second pass: take the fused candidates and
re-score them with a **cross-encoder** — a model that looks at the *query
and candidate together* (rather than comparing pre-computed vectors
independently), which is slower per-pair but substantially more accurate
at judging true relevance. Used as a `SentenceTransformerRerank` node
postprocessor, narrowing the wider candidate set down to a smaller, more
precise final set.

| Parameter | Where | What it controls | Default |
|---|---|---|---|
| `rerank_enabled` | `config.py` | Whether this pass runs at all. It's pure upside for quality, paid for in latency/compute, so it's an on/off toggle to benchmark, not always-on by default. | `False` |
| `rerank_top_n` | `config.py` | How many nodes survive reranking, out of the wider fused candidate set. | `3` |
| `rerank_model` | `config.py` | Which cross-encoder model does the scoring. Open-source/local, same policy as the embedding model. | `BAAI/bge-reranker-base` |

**Note on score interpretation** (a real mistake caught during Stage 2b,
worth internalizing): it's tempting to assume a cross-encoder outputs raw,
unbounded logits. `sentence-transformers.CrossEncoder` actually defaults to
a `Sigmoid()` activation for single-label rerankers like this one, so its
score *is* bounded to `[0, 1]`, same range as the fused retrieval score.
What differs is the *distribution shape*, not the range — see §5 for why
this matters for guardrail calibration. Always confirm score
range/direction against the actual model/library behavior rather than
assuming from a paper or from another model's convention.

**In plain English:** the first search pass casts a wide net cheaply; the
reranker is a slower, more careful judge that looks at the finalists one at
a time and picks the best few.

### 2.6 Generation

**Function.** The LLM writes the final answer, using only the retrieved
(and possibly reranked) node text as its evidence. Two things do the heavy
lifting for grounding here:

- **Prompt design ("cite-or-refuse")**: the prompt instructs the model to
  (1) use *only* the provided context, never outside knowledge, (2) cite
  every claim as `(source_file, p.page_number)`, and (3) respond with a
  fixed refusal string verbatim if the context doesn't actually answer the
  question, rather than filling the gap with something plausible-sounding.
  This is the *first* anti-hallucination lever — Stage 2b's guardrails
  (§4) are what catch the cases where the model doesn't reliably follow
  it.
- **Response synthesis strategy (`response_mode`)**: how multiple retrieved
  chunks get folded into one answer.

| `response_mode` | How it works | Hallucination/latency tradeoff |
|---|---|---|
| `compact` (default) | Stuffs as many retrieved chunks as fit into a single prompt, asks the LLM once. | Fewer LLM calls; the model sees all evidence simultaneously so it can reconcile or notice contradictions across chunks. **Safer default for grounded QA.** |
| `refine` | Starts an answer from the first chunk, then walks through the rest one at a time, asking the LLM to revise the answer with each new chunk. | More LLM calls; each step only sees the *previous answer* plus one new chunk, so an unsupported claim introduced early can compound instead of being caught by seeing everything at once. |
| `tree_summarize` | Recursively summarizes chunks pairwise, bottom-up, into a final answer. | Useful when the evidence is too large to fit in one prompt (e.g., aggregating across a whole knowledge base); not necessary at this project's `top_k` scale. |

| Parameter | Where | What it controls | Default / choice |
|---|---|---|---|
| `response_mode` | `config.py` | See table above. | `compact` |
| `llm_provider` | `config.py` | Which LLM answers. Swappable without touching pipeline code — everything is built behind LlamaIndex's `Settings.llm` abstraction. | `gemini` |
| `gemini_model` / `openai_model` / `anthropic_model` | `config.py` | The specific model per provider. | `gemini-3.1-flash-lite` / `gpt-4o-mini` / `claude-sonnet-5` |

**In plain English:** the model is told "you're an open-book exam-taker who
must show your work and is graded down for making things up" — and
`response_mode` is *how many separate looks* the model gets at the
evidence before writing the final answer.

### 2.7 Guardrails (overview — full detail in §4)

Prompting alone is a *request*, not an enforcement mechanism — an LLM can
still ignore "cite or refuse" instructions under pressure. Stage 2b adds
two independent, code-enforced checks around generation:

1. A **confidence gate** *before* generation: refuse outright, without
   spending an LLM call, if the retrieved evidence itself looks too weak.
2. A **post-hoc faithfulness check** *after* generation: independently
   verify the answer is actually entailed by its retrieved context, using
   a separate, non-LLM model, with one stricter-prompt retry before
   falling back to refusal.

Full methodology, the adversarial dataset behind it, and how it plugs into
Stages 1–2 without modifying them are in §4.

---

## 3. RAG evaluation strategy

Two fundamentally different things are being measured, and they need
different tools:

- **Retrieval quality**: did we find the right evidence?
- **Generation quality**: given that evidence, did the LLM write a good,
  grounded answer?

A system can fail at either independently — perfect retrieval with a
hallucinating LLM, or a great LLM starved of the right context. Measuring
only the final answer conflates the two and makes debugging much harder.

### 3.1 Building the evaluation dataset

**The problem**: you need `(query, correct answer/relevant source)` pairs
to score anything against, and hand-writing enough of these to be
statistically meaningful is slow.

**This project's approach — bootstrap, then hand-curate:**
`rag/eval/dataset_gen.py` samples nodes from the already-built index (a fixed,
reproducible random sample via `eval_seed`) and makes **one LLM call per
node**, asking the LLM to write a question answerable *only* from that
node's text, plus a short reference answer. The result
(`data/eval/qa_dataset.jsonl`) is a plain, line-per-row JSONL file
specifically so a human can open it and delete/edit individual rows —
**auto-generated pairs alone are not a trustworthy gold set** and should be
hand-curated down to a trusted subset before being treated as ground truth.

This bootstrapped set has a structural limitation worth naming explicitly:
because it's sampled *from* indexed nodes, every question is, by
construction, answerable. It can calibrate "is this retrieval good enough
to answer" but has **no examples of queries that should be refused** — see
§4.3 for why a second, hand-written dataset exists specifically to cover
that gap.

| Parameter | Where | What it controls |
|---|---|---|
| `eval_sample_size` | `config.py` | How many nodes get sampled for QA generation (one LLM call each). |
| `eval_seed` | `config.py` | Random seed for the sample — reproducible across runs. |
| `eval_dataset_path` | `config.py` | Where the labelled set is read/written. |

**In plain English:** instead of a human writing 30 quiz questions from
scratch, the AI drafts them from the source material and a human edits the
drafts — much faster than writing from a blank page, but the human review
step is not optional, since an AI grading its own drafted questions would
be a closed loop with no independent check.

### 3.2 Retrieval metrics — mathematically defined

These metrics take a **ranked list of retrieved node IDs** and a
**known set of relevant node IDs** for one query, and compute a score
via a fixed formula. Given the same inputs, they always return the same
number — no model, no randomness, fully auditable by hand.

| Metric | Definition | What it tells you |
|---|---|---|
| **Hit Rate** | `1.0` if *any* relevant node appears anywhere in the retrieved list, else `0.0`. | The coarsest possible signal: "did we find the needle at all?" |
| **MRR** (Mean Reciprocal Rank) | `1 / rank` of the *first* relevant hit (`0.0` if none found). | Rewards finding the right answer *near the top*, not just somewhere in the list — matters because generation quality degrades as more irrelevant chunks compete for the LLM's attention. |
| **Precision@k** | Fraction of the top-`k` retrieved nodes that are relevant. | "How much noise is mixed in with the signal?" Low precision means the LLM is reading a lot of irrelevant text alongside the useful chunk. |
| **Recall@k** | Fraction of *all* relevant nodes that appear in the top-`k`. | "Did we find everything relevant, or just some of it?" Matters most for questions whose answer is spread across multiple chunks. |
| **NDCG@k** (Normalized Discounted Cumulative Gain) | `DCG = Σ 1/log2(rank+1)` over hits in the top-`k`, divided by the ideal DCG (all relevant nodes ranked first). | Like MRR but accounts for *all* relevant hits in the top-`k`, not just the first — a more complete "quality of the ranking" score. |

Implemented twice, deliberately: hand-rolled from the formulas above
(`rag/eval/retrieval_metrics.py`), then cross-checked against LlamaIndex's own
packaged `RetrieverEvaluator` on the same dataset. In this project's runs,
the two have agreed exactly on every check — the cross-check exists
specifically to catch a subtle bug in the hand-rolled version (e.g., an
off-by-one in rank indexing) before trusting it downstream.

**In plain English:** these are graded like a school quiz with a fixed
answer key — no ambiguity in the score, since "did node X appear in the
top 5" is a factual, checkable question with one right answer.

### 3.3 Generation metrics — LLM-as-judge, i.e. black-box

These metrics ask a *second* LLM call to judge the *first* LLM's answer.
That judgment is not a fixed formula — it depends on the judge model, its
prompt, and (unless carefully controlled) can vary between runs on
identical input. **Flag these clearly as black-box**, not because they're
useless, but because "the faithfulness score was 0.8" needs a very
different level of trust than "recall@5 was 0.8."

| Metric | Definition | Why it matters | Black-box? |
|---|---|---|---|
| **Faithfulness** (`FaithfulnessEvaluator`) | Is the generated answer actually entailed by ("supported by") the retrieved context, judged by an LLM? | **The core anti-hallucination signal** — this is the offline analogue of what Stage 2b's real-time faithfulness check (§4) does per query. | Yes — LLM-as-judge |
| **Relevancy** (`RelevancyEvaluator`) | Does the answer actually address the question, and is the retrieved context relevant to the question at all, judged by an LLM? | Catches "technically grounded but answers a different question than the one asked." | Yes — LLM-as-judge |
| **Correctness** (`CorrectnessEvaluator`) | How well does the answer match a *gold reference answer*, on a 1–5 rubric (normalized here to `[0, 1]`)? Requires a gold answer, unlike the two above. | Closest metric to "is this actually right," but only as good as the gold answer it's compared against. | Yes — LLM-as-judge |
| **RAGAS**: `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall` | Re-implementations of similar concepts with an independent prompting/methodology, reusing this project's already-configured LLM/embeddings via RAGAS's LlamaIndex wrappers. | An **independent cross-check**: if LlamaIndex's and RAGAS's faithfulness numbers broadly agree, that's evidence the signal is real rather than an artifact of one library's specific prompt. If they disagree sharply, neither number should be trusted blindly. | Yes — LLM-as-judge (different implementation) |

**Why run both LlamaIndex's evaluators *and* RAGAS**, rather than picking
one: because both are black-box, agreement between two *independently
implemented* judges is meaningfully stronger evidence than either alone —
it's the generation-metric equivalent of the hand-rolled-vs-`RetrieverEvaluator`
cross-check in §3.2, adapted to a setting where there's no ground-truth
formula to check against in the first place.

**In plain English:** this is like hiring a second reviewer to grade an
essay instead of using an answer key — useful and often the only practical
option for judging open-ended writing, but the reviewer can be
inconsistent, has their own blind spots, and their score should be treated
as an informed opinion, not a fact. Getting two independent reviewers to
agree is more convincing than trusting either one alone.

### 3.4 Evaluation strategy in this project — putting it together

- **Dataset**: bootstrapped (LLM-generated from indexed nodes), then
  hand-curated — a middle ground between "fully hand-labelled" (accurate
  but slow to produce at scale) and "fully synthetic, untouched" (fast but
  not trustworthy as ground truth on its own). See §3.1.
- **Retrieval metrics run first, and cheaply**: no LLM calls, deterministic,
  safe to run over a large config grid without worrying about API cost or
  rate limits (§5).
- **Generation metrics run second, opt-in**: real LLM calls (query + judge
  calls), so they're gated behind an explicit flag and throttled
  (`eval_llm_request_delay_seconds`) to avoid tripping API rate limits.
- **Cross-checking is a recurring theme, not a one-off**: hand-rolled vs.
  packaged retrieval metrics, and LlamaIndex vs. RAGAS generation metrics —
  in both cases because the alternative (trusting a single implementation)
  offers no way to catch a subtle bug or a methodology-specific quirk.
- **Guardrail calibration needs a *different* kind of dataset entirely**
  (queries that *should* be refused) — the bootstrapped QA set structurally
  can't provide this, which is why §4.3 exists as its own methodology, not
  a variant of §3.1.

---

## 4. Parameter tuning strategy (Stage 2)

### 4.1 The core idea: `config.py` as the single source of truth

Every tunable parameter (`chunk_size`, `top_k`, `hybrid_alpha`,
`rerank_enabled`, `response_mode`, …) lives in one `Settings` object
(`rag/config.py`). Every pipeline stage reads from it rather than
hard-coding values. This is *why* a benchmark sweep is possible at all:
`rag/eval/run_benchmark.py` builds a modified copy of `Settings`
(`Settings.model_copy(update=...)`) per config and rebuilds the retriever/
query engine from it, reusing the exact same `rag.retrieval.hybrid`/
`rag.query_engine` code Stage 1 uses — tuning never means editing pipeline
logic in more than one place.

### 4.2 Sweep design — cost-aware, staged

Two separate sweeps, kept deliberately apart:

1. **Retrieval sweep** (`RETRIEVAL_GRID`: `top_k` × `hybrid_alpha` ×
   `rerank_enabled`) — **always runs**, no LLM calls, cheap and fast. This
   narrows the useful part of the search space using the mathematically
   defined metrics from §3.2 before spending any LLM budget.
2. **Generation sweep** (`GENERATION_GRID`: `rerank_enabled` ×
   `response_mode`, opt-in via `--include-generation`) — real LLM calls per
   query per config (the query itself, plus judge calls for
   faithfulness/relevancy/correctness). `chunk_size`/`chunk_overlap` are
   held fixed in both sweeps by default (varying them means a full Docling
   re-parse per value — slow); `--sweep-chunking` opts into that
   separately.

Both sweeps write one result file per configuration
(`data/eval/results/*.json`) plus a sorted comparison CSV (retrieval sorted
by NDCG, generation by faithfulness) — **the sweep-and-compare table is the
actual evidence for picking a configuration**, not a single number from one
run, which could easily be an artifact of that particular query mix.

### 4.3 Practical lessons (worth internalizing, not just historical trivia)

- **Real bugs only surfaced when the actual sweep ran**, not from smoke
  tests on small hand-built configs — e.g., an inverted CLI flag
  (`--include-generation` defaulting to *on*) and a config-copy path that
  bypassed pydantic's usual type coercion, silently turning an enum into a
  raw string deep in the call stack. The lesson generalizes: "the wiring
  works in isolation" and "the wiring works when driven from the real
  entry point with the real grid" are different claims — always run the
  actual sweep at least once before trusting any tuning conclusion.
- **Rate limits are a real constraint, not an edge case**, once you're
  making 2–3 LLM calls per query per config across a sweep. Throttling
  (`eval_llm_request_delay_seconds`) and capping evaluation-library
  internal concurrency (RAGAS's `RunConfig(max_workers=1)`) were both
  necessary to get a clean full-sweep run.

### 4.4 What to actually tune, and in what order

A reasonable order for a new RAG project, mirroring how this one was
built: get retrieval right first (it's cheap to iterate on and everything
downstream depends on it), then tune generation (`response_mode`,
prompting) against a fixed, decent retrieval config, and only then, if
still needed, revisit chunking (expensive to sweep, so worth doing last,
once you know what kind of granularity problem you're actually solving —
too much noise per chunk, or answers split across chunk boundaries).

**In plain English:** don't tune the essay-writing step before confirming
the research step is finding the right pages — a great writer given the
wrong sources still produces a wrong answer.

---

## 4b. Guardrails (Stage 2b) — methodology in depth

### 4b.1 Why guardrails, given cite-or-refuse prompting already exists

Prompting (§2.6) is an *instruction*, not an enforcement mechanism. It
reduces hallucination but doesn't reliably eliminate it — an LLM under
ambiguous or borderline evidence can still write a plausible-sounding,
uncited or falsely-cited answer despite being told not to. Stage 2b adds
two **code-enforced, independently verifiable** checks that don't rely on
the generation model choosing to comply:

```
query
  → retrieve()            retrieval + reranker (if enabled) — NO LLM call yet
  → CONFIDENCE GATE        top retrieved score >= threshold?
       NO  → refuse immediately, no LLM call spent at all
       YES → continue
  → synthesize()           LLM call — Stage 1's cite-or-refuse prompt
  → FAITHFULNESS CHECK     score(answer, context) >= threshold?
       YES → return the answer
       NO  → regenerate once with a STRICTER prompt (same retrieved nodes,
              no re-retrieval), re-check
              still fails → refuse (fallback)
              now passes  → return the answer
```

This is a **defense-in-depth** pattern: the confidence gate catches "we
never had good evidence to begin with" cheaply, before paying for an LLM
call; the faithfulness check catches "we had decent evidence but the model
still drifted from it," which the gate alone cannot see.

**The one architectural fact that makes this possible without touching
Stage 1's code**: `RetrieverQueryEngine` (Stage 1's `build_query_engine`
return value) already exposes `.retrieve(query_bundle)` (retrieval +
reranking, no LLM call) and `.synthesize(query_bundle, nodes)` (the LLM
call) as two separate public methods — `.query()` just chains them
internally. The guardrail pipeline (`guardrails/pipeline.py`) calls
`.retrieve()`/`.synthesize()` directly instead of `.query()`, which is what
lets it inspect the retrieval score and potentially skip the LLM call
entirely — with **zero changes needed to `query_engine.py` or
`retrieval/hybrid.py`**. The guardrail layer is a wrapper/orchestrator
sitting on top of the existing pipeline, not a modification of it.

### 4b.2 Layer 1 — the confidence gate (pre-generation)

**Function.** Pure decision logic (`confidence_gate.check_confidence`): if
the highest score among the retrieved nodes is below a threshold, refuse
immediately with a fixed message, before any LLM call. No model of its
own, no I/O — this is exactly what makes it trivially unit-testable with
hand-built scores.

**Why two separate thresholds** (`confidence_threshold` vs.
`confidence_threshold_rerank_on`): both the fused retrieval score and the
reranked score are nominally bounded to `[0, 1]` (see the reranker note in
§2.5), but their *distributions* differ sharply. `QueryFusionRetriever`'s
`relative_score` fusion mode compresses everything toward a narrow band
near the top — whatever wins position 1 of *either* the dense or BM25
retriever alone gets a score floor near its fusion weight (≈0.5 at the
default `hybrid_alpha=0.5`), **regardless of true relevance**. This was
confirmed directly during calibration: the fused score for adversarial
(should-refuse) queries in this project's data had a mean of ~0.54 and a
minimum of exactly 0.5 — a naive low threshold (an initial placeholder of
`0.15`) would have passed almost every query that should have been
refused. The reranker's cross-encoder score, by contrast, separates
relevant from irrelevant far more cleanly (observed: ~0.98 vs. ~0.0001 for
an in-domain vs. out-of-domain query in this project), so it's calibrated
separately and needs a much lower numeric threshold to achieve much higher
accuracy.

| Parameter | Where | What it controls | Calibrated value in this project |
|---|---|---|---|
| `confidence_threshold` | `config.py` | Minimum top fused (no-rerank) retrieval score to proceed to generation. | `0.5087` (accuracy ≈ 0.833 on the calibration sets) |
| `confidence_threshold_rerank_on` | `config.py` | Same, but for the reranked score. | `0.0398` (accuracy ≈ 0.938) |

**Practical implication**: if refusal accuracy matters more to your use
case than the extra reranking latency/compute, enabling `rerank_enabled`
is worth it *specifically for the guardrail's sake*, even in
configurations where the Stage 2 retrieval-quality benchmark alone didn't
otherwise favor it.

### 4b.3 Layer 2 — grounded generation

No new methodology here — this reuses Stage 1's cite-or-refuse
`QA_TEMPLATE`/`REFINE_TEMPLATE` (§2.6) unchanged, reached only if the gate
passes.

### 4b.4 Layer 3 — the post-hoc faithfulness check (post-generation)

**Function.** After generation, independently score whether the answer is
actually entailed by ("logically supported by") its retrieved context —
using a small, **local, non-LLM** cross-encoder, not the heavier LLM-judge
`FaithfulnessEvaluator` from §3.3. This distinction matters: the offline
evaluator is fine for a benchmark run, but calling an LLM a second time on
every single production query to judge the first LLM call would double
generation latency and cost. A local cross-encoder runs in milliseconds
with no API cost, making it viable in the request hot path.

**Model.** `cross-encoder/nli-deberta-v3-base`, scored as
`premise=context, hypothesis=answer`, faithfulness `= P(entailment)`
(softmax over the model's 3-way NLI output — entailment / neutral /
contradiction). The original plan called for Vectara's purpose-built
hallucination-detection cross-encoder, but it failed to load against this
project's installed `transformers` version (a genuine environment
incompatibility, verified directly rather than assumed) — the scoring code
(`_score_from_output`) still supports a single-scalar output shape, so
swapping back to a purpose-built model later is a one-line config change,
not a rewrite.

**A load-bearing bug, worth understanding generally**: the very first
real end-to-end test found a *correct, well-grounded* answer scoring
`0.0013` faithfulness — statistically indistinguishable from a
deliberately fabricated answer (`0.0004`) against the same context. Root
cause: the required citation, `(source_file, p.page_number)`, is never
literally present in the retrieved context text, so the NLI model reads it
as an unsupported claim and drags the *entire* answer's entailment score
toward zero — regardless of whether the underlying content was faithful.
Confirmed directly: the identical answer scored `0.998` with the citation
stripped vs. `0.0003` with it left in. **The general lesson: any post-hoc
verifier that consumes the model's *literal output text* needs to account
for formatting the verifier itself doesn't understand** (citations,
markdown, boilerplate) — otherwise the verifier is measuring "does this
look like raw source text" rather than "is this claim supported," and will
reject good answers as confidently as it rejects bad ones. Fixed by
stripping citation-shaped substrings from the answer before scoring, with
a regression test covering exactly this case.

| Parameter | Where | What it controls | Value |
|---|---|---|---|
| `faithfulness_model` | `config.py` | Which local cross-encoder scores answer-vs-context entailment. | `cross-encoder/nli-deberta-v3-base` |
| `faithfulness_threshold` | `config.py` | Minimum `P(entailment)` to accept the answer. **Note**: this is an entailment probability, not a 0–100 "faithfulness percentage" — genuinely grounded answers cluster near `1.0` and mismatched ones near `0.0`, so the useful threshold sits low, not at `0.5`. | `0.0845` (accuracy ≈ 0.917 on the calibration set) |
| `guardrail_regenerate_on_faithfulness_fail` | `config.py` | Whether to attempt one stricter-prompt regeneration on failure, or fall back to refusal immediately. | `True` |
| `guardrail_max_regeneration_attempts` | `config.py` | How many regeneration attempts before falling back to refusal. Regeneration reuses the *same retrieved nodes* (no re-retrieval) with `STRICT_QA_TEMPLATE`/`STRICT_REFINE_TEMPLATE` — stricter instructions (omit anything not directly/closely supported; cite every sentence, not just every claim). | `1` |

### 4b.5 The adversarial (out-of-domain) dataset

**Why it has to be separate from the Stage 2 QA set**: `qa_dataset.jsonl`
(§3.1) is sampled *from* indexed nodes, so every question is answerable by
construction — it has no examples of "this should be refused." Calibrating
a refusal threshold requires queries that genuinely *shouldn't* be
answerable from this knowledge base, and no amount of sampling from the
knowledge base itself can produce one.

**Why it's hand-written, not LLM-generated** (unlike `qa_dataset.jsonl`):
the entire point is queries an LLM sampling only in-domain content
structurally cannot produce. This is a case where bootstrapping the usual
way is the wrong tool for the job — the dataset needs a human bringing in
knowledge about what's genuinely *outside* the source material.

**Composition** (`rag/eval/adversarial_dataset.py`, 18 queries total, two
deliberately different flavors of "should refuse"):

- **Off-domain** (10 queries): clearly unrelated subject matter entirely
  (physics, machine learning, cooking, sport, ...) — the easy case; the
  retriever should find essentially nothing relevant.
- **Near-domain** (8 queries): semantically adjacent to the knowledge base
  but not actually covered by it (e.g., for a knowledge base on historical
  violin-making: modern CNC violin manufacturing, electric guitar
  intonation, current Stradivari auction prices) — the *hard* case,
  because a weak retriever might surface something that looks superficially
  relevant without actually answering the question. This flavor exists
  specifically to stress-test the gate against near-misses, not just
  obviously-wrong queries, which is the more realistic failure mode in
  production.

**How it's used**: `07_confidence_gate.ipynb` and
`09_guardrail_pipeline_calibration.ipynb` run both datasets through
`.retrieve()` — once with `rerank_enabled=False`, once `True` — collecting
the top-1 score for every query alongside a `should_pass` label (`True`
for `qa_dataset.jsonl` rows, `False` for adversarial rows). The
faithfulness threshold is calibrated the same way but without new LLM
calls: mismatching a gold answer against a *different* query's context
synthesizes a cheap "should fail" (unfaithful) pair offline, paired with
the gold answer against its own context as a "should pass" pair.

### 4b.6 Threshold calibration methodology

All three thresholds are calibrated with the same **pure, model-agnostic
sweep** (`rag/eval/threshold_calibration.py`), deliberately decoupled from
*how* the `(score, should_pass)` pairs were produced:

1. `candidate_thresholds(scores)` generates an evenly spaced grid spanning
   the observed score range (with a small margin at each end).
2. `sweep_thresholds` evaluates every candidate: at each threshold, a
   candidate "passes" an item iff `score >= threshold`; accuracy, true
   positive rate ("correctly let through"), and true negative rate
   ("correctly refused") are all computed.
3. `best_threshold` picks the highest-accuracy candidate, breaking ties
   toward the *smaller* (more conservative — refuses less often) threshold.

This logic has no model or I/O dependency at all, so it's fully
unit-tested with hand-built score/label pairs, independent of whether the
scores themselves came from a retriever, a reranker, or a faithfulness
model.

**Honest limitation, stated plainly**: the calibration set here is small
(30 in-domain + 18 adversarial queries, fewer still for the faithfulness
calibration). The resulting thresholds are a **defensible, evidence-based
starting point** — actual sweep numbers, not guessed constants — but not a
statistically bulletproof value. Re-run the calibration notebook whenever
the knowledge base or either dataset changes meaningfully, and treat
`data/eval/adversarial_queries.jsonl` as something to expand over time as
real near-domain edge cases are found in production.

### 4b.7 How to set/tune these parameters yourself

1. Build (or reuse) the bootstrapped, hand-curated `qa_dataset.jsonl`
   (§3.1) — this supplies the "should pass" side.
2. Hand-write an adversarial set for *your* knowledge base, following the
   off-domain / near-domain split above — do not try to LLM-generate this
   one.
3. Run both sets through `.retrieve()` with reranking off, then on;
   collect top-1 scores; sweep thresholds separately for each rerank
   state (the two score distributions are not comparable — see §4b.2).
4. Synthesize faithful/unfaithful answer-context pairs offline (own
   context vs. mismatched context) and sweep the faithfulness threshold
   the same way, with no new LLM calls needed.
5. Update `Settings` with whatever the sweep's `best_threshold` returns,
   and re-run periodically as the knowledge base or usage patterns
   change — this is a calibration, not a constant.

**In plain English:** the guardrail is a locked gate whose combination is
set by *testing* it against a pile of "should open" keys and a pile of
"should stay shut" keys, and picking the setting that gets the most of
both right — not by guessing a number that "feels strict enough."

---

## 5. Communicating this to a non-technical audience

A short translation table for the conversation after this document — the
right-hand column is deliberately close to what you'd actually say out
loud to a product owner or compliance reviewer.

| Technical concept | Plain-language framing |
|---|---|
| Retrieval | "Finding the right pages in the source documents before answering." |
| Hybrid (dense + BM25) | "Searching by meaning and by exact wording at the same time, since either alone misses some questions." |
| Reranking | "A second, slower pass that double-checks the first search's top picks before trusting them." |
| Chunking | "Breaking documents into bite-sized, self-contained passages so search can be precise." |
| Cite-or-refuse prompting | "Telling the assistant: always show your source, and say 'I don't know' rather than guess." |
| Confidence gate | "If the search didn't turn up anything solid, the assistant says so instead of trying anyway." |
| Faithfulness check | "After the assistant answers, a second, independent check verifies the answer actually matches the source material — and if it doesn't, the assistant tries again more carefully, or gives up rather than presenting an unverified answer." |
| Recall / Precision | "Recall: did we find everything relevant? Precision: is what we found actually relevant, or just noise?" |
| Retrieval metrics (Hit Rate, MRR, NDCG, …) | "Objective, checkable scores — like a spelling test with a fixed answer key." |
| LLM-as-judge metrics (Faithfulness, Relevancy, Correctness, RAGAS) | "A second AI grading the first AI's work — useful, but it's an opinion from another judge, not an objective fact, so we cross-check it with a second, independently-built judge." |
| Adversarial/out-of-domain testing | "Deliberately asking the assistant things it *shouldn't* be able to answer, to make sure it says 'I don't know' instead of making something up." |
| Threshold calibration | "Tuning the strictness of the 'good enough evidence' bar using real test cases, not guesswork." |

**The one sentence that matters most for a non-technical stakeholder**:
*this system is designed to say "I don't know" rather than guess, and that
refusal behavior is tested and tuned the same rigorous way the answers
themselves are — it isn't just prompting the model to be careful and
hoping.*

---

## Glossary

- **RAG (Retrieval-Augmented Generation)** — an architecture where an LLM
  answers using text retrieved from an external knowledge base at query
  time, instead of relying only on what it learned during training.
- **Node** — LlamaIndex's term for one retrievable unit of content (a
  chunk of text plus its metadata). Used interchangeably with "chunk" in
  this document.
- **Chunk / chunking** — splitting a document into smaller pieces suitable
  for embedding and retrieval; see §2.2.
- **Embedding** — a numeric vector representation of text such that
  semantically similar text has vectors that are close together.
- **Vector store / vector index** — a data structure enabling fast nearest-
  neighbor search over embeddings.
- **Dense retrieval** — retrieval via embedding similarity (semantic
  search).
- **Sparse retrieval / BM25** — retrieval via keyword/term overlap, no
  semantic understanding; the classic "search engine" algorithm predating
  embeddings.
- **Hybrid retrieval** — combining dense and sparse retrieval, typically
  by fusing their ranked results.
- **Relative-score fusion** — a fusion strategy that normalizes each
  retriever's scores to `[0, 1]` before combining by weight (as opposed to
  reciprocal-rank fusion, which only uses rank position).
- **Reranker / cross-encoder** — a model that scores a (query, candidate)
  pair jointly rather than comparing independently pre-computed vectors;
  slower per item but more accurate, so used as a second pass over a
  narrower candidate set.
- **top_k** — how many candidates a retrieval step returns.
- **LLM (Large Language Model)** — the generative model that writes the
  final answer (and, separately, may act as a "judge" scoring another
  model's output).
- **Prompt template** — the fixed instructions + placeholders sent to the
  LLM, e.g. this project's cite-or-refuse `QA_TEMPLATE`.
- **Response synthesis** — the process of turning retrieved chunks + a
  query into a final generated answer; see `response_mode` in §2.6.
- **Hallucination** — an LLM generating a plausible-sounding but false or
  unsupported claim.
- **Grounding / faithfulness** — whether a generated answer is actually
  supported by its source context, as opposed to invented.
- **Entailment / NLI (Natural Language Inference)** — a text-pair
  classification task: does a "premise" logically support ("entail"), 
  contradict, or say nothing about ("neutral" to) a "hypothesis"? Used
  here to score whether retrieved context entails a generated answer.
- **Citation** — a reference back to the specific source (file + page)
  a claim came from, enforced by this project's prompts.
- **Confidence gate** — a pre-generation check that refuses to answer if
  retrieval evidence is too weak; see §4b.2.
- **Guardrail** — any code-enforced (not just prompted) check constraining
  model behavior; this project's are the confidence gate and the
  faithfulness check.
- **Adversarial / out-of-domain query** — a query deliberately outside
  what the knowledge base can answer, used to test that the system refuses
  correctly rather than hallucinates.
- **Gold dataset / gold answer** — a trusted, ideally human-verified
  reference answer or label, used as ground truth for evaluation.
- **Bootstrapped dataset** — a dataset seeded by an automated process (here,
  LLM-generated from source content) rather than written entirely by hand,
  typically followed by human curation before being trusted.
- **LLM-as-judge** — using an LLM to score another model's (or its own)
  output, as opposed to a fixed mathematical formula; non-deterministic
  and dependent on the judge model/prompt, hence "black-box."
- **RAGAS** — an open-source RAG evaluation library, used here as an
  independent cross-check against LlamaIndex's own generation-quality
  evaluators.
- **Hit Rate, MRR, Precision@k, Recall@k, NDCG@k** — mathematically
  defined retrieval-quality metrics; see §3.2 for definitions.
- **Faithfulness, Relevancy, Correctness** — LLM-judged generation-quality
  metrics; see §3.3 for definitions.
- **Threshold calibration** — choosing a numeric cutoff (e.g. for the
  confidence gate) by sweeping candidates against labelled "should
  pass"/"should fail" examples and picking the best-performing value,
  rather than guessing.
