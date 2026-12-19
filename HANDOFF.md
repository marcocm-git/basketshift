# HANDOFF NOTES (for next agent)

Spec: `../basketshift_copilot_blueprint.md`. Project root: `basketshift/`.

**Environment (actual).** Verified on **Linux, Python 3.11.15, scikit-learn 1.9.1**. venv at
`basketshift/.venv`. Run python as `.venv/bin/python <script>` from `basketshift/`.
Prefix matplotlib-importing commands with `MPLCONFIGDIR=/tmp/mpl` (the default cache dir is
read-only here). On Windows the only change is activating the venv with
`.venv\Scripts\activate`; everything else is the same.

> **sklearn pickle-version gotcha (real, we hit it).** The originally committed
> `models/ecoscore_model.joblib` was trained on sklearn **1.10.0** but this env installs
> **1.9.1**, so the pickle failed to load (`TypeError` in `sklearn.tree._tree.Tree`).
> **Fix:** re-run `MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/train_and_eval.py` to
> regenerate a model matching the installed sklearn. Done in this env; model now loads.

## Status: all blueprint files built, pipeline verified, UX polished, tests added
- [x] requirements.txt (`>=` pins; added `pytest>=8`; header corrected to Linux/3.11 reality)
- [x] scripts/fetch_data.py: ran OK. OFF returns many **HTTP 503 (rate limit)**, now with exponential backoff
  and 2s between requests. Raw cache at `data/raw/off_spain_raw.json`; rebuild offline with `--use-cache`.
- [x] data: 1,470 clean products, **29.5% missing Eco-Score** (a149 b182 c218 d246 e241 missing434)
- [x] scripts/train_and_eval.py: **Baseline acc 0.466 / F1 0.436 vs RF acc 0.601 / F1 0.598**
- [x] app/features.py (shared features), app/recommender.py, app/main.py, app/static/index.html, README.md
- [x] smoke_test.py: PASS
- [x] API endpoints all return 200 (tested via in-process boot)
- [x] pytest suite in `tests/` (10 tests): real engine, asserts swap invariants + Pareto math

## Decisions / deviations from blueprint
- Swap engine uses **char_wb 3-5 n-gram TF-IDF** (not word TF-IDF): word TF-IDF gave sim < 0.1 for most meats
  due to Spanish accents/plurals. With chars, most C/D/E items have a match > 0.25. Same-category bonus +0.10.
- Swap candidates must have a **real** A/B grade (never swap to an AI-predicted grade).
- **Tiered candidate selection (FEAT-002):** swaps prefer the same `main_category`, then the same coarse
  food group (meats/hams/sausages/fish → animal-protein; cheeses/dairies/yogurts → dairy; etc.), then global
  only as a fallback. A broader tier is used solely when the narrower one has no real A/B match over 0.25.
- Sample receipt (`build_sample_receipt` in app/main.py) picks real C/D/E products matched by regex,
  prefers ones with a good swap, and asks for MISSING-score items on 3 lines. Receipt text = real product name.
- FastAPI uses `lifespan` instead of deprecated `on_event`.

## Done since last handoff (previously open TODOs)
- [x] **Swap quality improved** — tiered same/coarse-category preference keeps meat/dairy swaps coherent
  (cheeses stay in cheeses/dairy, hams stay in meat-group). Covered by a test that fails if tiering is reverted.
- [x] **prefers-reduced-motion added** — animations degrade gracefully; keyboard interaction supported.
- [x] **Export plan** button added.
- [x] **Per-item CO2 visual** added.
- [x] **Apply/undo swap** with toast confirmation + animated running total.
- [x] **pytest suite added** (`tests/test_recommender.py`, `tests/conftest.py`): builds the real BasketShift
  once and asserts missing-score prediction, best_swap = real a/b target + proxy-derived CO2 saving, the
  tiered category preference, and analyze_basket Pareto consistency.
- [x] **UI verified** via **in-process HTTP boot + static DOM/JS analysis** of `index.html`, **not** a live
  browser pass — Chromium crashes under this sandbox, so no Playwright screenshots were taken. A manual
  `uvicorn app.main:app --reload` + browser check is still worth doing before a demo.

## Still open / nice-to-have
1. Fetch more data (`python scripts/fetch_data.py --pages 2`, slow due to 503s) to reach ~3k products,
   then retrain — would give meats more plant-based/poultry A/B targets and raise swap coverage.
2. RF top features surfaced in the Benchmark tab.
3. Save the Copilot prompts/outputs for report Appendix 8.
4. Console output of product names on Windows can be mojibake in PowerShell (cosmetic; smoke_test
   reconfigures stdout to UTF-8).
