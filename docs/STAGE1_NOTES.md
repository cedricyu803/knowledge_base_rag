# Stage 1 (Dev RAG) — Build Notes

Issues encountered during install/build, and the current to-do list, as of
this session. See [PLAN.md](PLAN.md) for the overall architecture plan.

---

## Issues encountered

**1. Python 3.14.6 wheel availability (turned out fine)**
The venv uses Python 3.14.6, very new — compiled-dependency wheels (torch,
onnxruntime) often lag new Python releases. Checked upfront: torch,
onnxruntime, and everything else in `requirements.txt` all had prebuilt
`cp314` wheels. No actual blocker here.

**2. `llama-index-retrievers-bm25` pinned an unbuildable dependency**
It hard-pins `PyStemmer<3`, which has no prebuilt wheel for Python 3.14 —
pip tried to build it from source, which required downloading
`libstemmer_c` from snowballstem.org, which failed on an SSL certificate
error. Rather than fight that pin, dropped the package and implemented
BM25 directly with `rank-bm25` (pure Python, no compiled extension)
wrapped in a small custom LlamaIndex retriever (`src/rag/retrieval/hybrid.py`)
— arguably more pedagogically transparent anyway.

**3. Docling tried to download an OCR model from modelscope.cn**
Docling's default pipeline eagerly initializes an OCR engine (RapidOCR)
even before checking if a page needs it, and that download also failed on
SSL. Since the knowledge base PDFs already have a real text layer, OCR was
disabled (`do_ocr=False` in `src/rag/ingestion/parser.py`) — not needed
here, and sidesteps the issue.

**4. A systemic SSL/TLS trust problem on this network**
Even with OCR disabled, Docling's layout-detection model download from
huggingface.co failed with a *different* SSL error (`unable to get local
issuer certificate`). PyPI downloads had worked fine throughout, but
huggingface.co / modelscope.cn / snowballstem.org all failed — the
signature of a TLS-intercepting proxy, VPN, or antivirus whose root
certificate isn't in Python's trust store. Fixed (per user's choice) by
installing `pip-system-certs` so Python trusts the same root CAs Windows
already does. Confirmed working afterward.

**5. One PDF page crashed Docling internally (`std::bad_alloc`)**
Non-fatal (that one page's content was skipped, the rest of the file still
parsed), but it exposed that batch parsing wasn't resilient to per-file
failures. Added a try/except around each PDF in `parse_knowledge_base` so
one bad file can't take down the whole ingestion run.

**6. Ingestion was accidentally coupled to a working LLM API key**
`configure_llamaindex_settings` built the Gemini LLM client even for pure
ingestion (parse/chunk/embed), which never calls the LLM. Worse,
LlamaIndex's `GoogleGenAI` wrapper eagerly validates the API key with a
live call on construction — so ingestion couldn't even start without a
working key. Fixed by splitting config into `configure_embeddings()` (used
by ingestion) vs `configure_llamaindex_settings()` (embeddings + LLM, used
only when actually querying).

**7. Open / deferred: the `GEMINI_API_KEY` in `.env` is invalid**
Fixing #6 unblocked ingestion, but that same eager-validation behavior
surfaced a real problem: Google's API rejects the current key (`400
API_KEY_INVALID`). Ingestion doesn't need it, but generation/query-testing
does. **Deferred at the user's request** — see to-do list below.

---

## To-do list — Stage 1 (Dev RAG)

- [x] Verify wheel availability for key deps on Python 3.14
- [x] Scaffold repo structure (`src/rag`, `data/`, `notebooks/`,
      `requirements.txt`, `.env.example`, `pyproject.toml`)
- [x] Implement `config.py` (pydantic-settings; `configure_embeddings` vs
      `configure_llamaindex_settings` split)
- [x] Install Stage 1 dependencies (resolved PyStemmer/cp314 build blocker,
      SSL trust store issue)
- [x] Implement ingestion: Docling parser + chunking + pipeline (OCR
      disabled, per-file error resilience added)
- [x] Implement hybrid retrieval (dense + custom BM25 retriever + fusion)
      and optional reranker
- [x] Implement generation (prompts + response synthesis wrapper) and
      `query_engine.py`
- [x] Build Streamlit dev tuning app (`app_dev.py`)
- [x] Write illustrative Jupyter notebooks (parsing/chunking, hybrid
      retrieval, synthesis + query engine)
- [x] pip install -e . for editable `rag` package
- [x] Full ingestion smoke test against the real `knowledge_base` —
      completed: 824 nodes indexed (699 text, 80 heading, 44 picture, 1
      table), persisted to `data/storage/`
- [x] Add `ruff` (lint + format) and a pre-commit hook that runs `ruff
      check --fix` + `ruff format` on staged `.py` files (notebooks
      excluded). Also ran ruff once across the whole existing codebase —
      fixed 35 pre-existing issues (unused imports, `typing.List` →
      `list`/`X | None` now that `from __future__ import annotations` is
      used everywhere, import sorting). Two `UP042` (`StrEnum`) suggestions
      left as-is deliberately — `class X(str, Enum)` is still a fine
      pattern. **Caveat:** `.git/hooks/` is not tracked by git, so this
      hook only applies on this machine — it won't come along on a clone.
      If this is ever shared, worth migrating to a tracked
      `.pre-commit-config.yaml` (the `pre-commit` framework) instead.
- [x] Add free GitHub Actions security scanning: `.github/dependabot.yml`
      (weekly pip + github-actions dependency update PRs) and
      `.github/workflows/security.yml` running `pip-audit -r requirements.txt`
      (dependency CVEs, via PyPI/OSV advisory DBs) and `bandit -r src
      app_dev.py` (Python security lint) on push/PR/weekly schedule. Also
      added both as local dev tools so they can be run before pushing. One
      real finding from Bandit: a bare `except Exception: continue` in
      `parser.py`'s `_picture_caption` (deliberate — one unresolvable
      caption ref shouldn't drop the rest) — suppressed with a justified
      `# nosec B112` rather than left to fail every future CI run. Both
      tools ran clean against the current codebase/dependencies otherwise.
      Added a third job, Gitleaks (`gitleaks/gitleaks-action@v2`, open
      source, full git history via `fetch-depth: 0`), for secret scanning —
      deliberately a workflow-level tool rather than relying on GitHub's
      native secret scanning, since that depends on repo visibility/plan
      (free on public repos, generally needs GitHub Advanced Security on
      private ones) which wasn't verifiable from this environment (no `gh`
      CLI available). Relevant here specifically since `.env` holds a real
      (if currently invalid) Gemini API key — confirmed `.env` is, and
      always has been, gitignored and never committed.
- [x] **Fix: Gitleaks failed on the first real PR** with `403 Resource not
      accessible by integration` on `GET /pulls/{n}/commits`. Cause:
      `gitleaks-action` needs `pull-requests: read` on `GITHUB_TOKEN` to
      determine which commits to scan on a PR run, and no `permissions:`
      block had been declared, so the token fell back to the repo's
      default policy (which didn't include that scope). Fixed by adding an
      explicit restrictive top-level `permissions: contents: read` plus a
      `pull-requests: read` override scoped to just the `secret-scan` job
      (least-privilege — the other two jobs don't need it).
- [X] **Fix `GEMINI_API_KEY` in `.env`** (regenerate at
      https://aistudio.google.com/apikey) — deferred at user's request
- [X] Once the key is fixed: run `app_dev.py` and notebook 3
      (`03_synthesis_and_query_engine.ipynb`) end-to-end to verify actual
      generation/query behavior (currently untested — ingestion and
      retrieval have been smoke-tested, generation has not)
- [X] Run notebooks 1–3 fully top-to-bottom at least once to confirm no
      other latent bugs (only spot-checked via equivalent one-off scripts
      so far, not the notebooks themselves)
