# HANDOFF NOTES (for next agent)

Spec: `../basketshift_copilot_blueprint.md`. Project root: `basketshift/`. venv: `../.venv` (Python 3.14).
Run python as: `& "..\.venv\Scripts\python.exe" <script>` from `basketshift/`.

## Status: all blueprint files built and pipeline verified end-to-end
- [x] requirements.txt (`>=` pins; blueprint's exact pins don't build on Py 3.14)
- [x] scripts/fetch_data.py: ran OK. OFF returns many **HTTP 503 (rate limit)**, now with exponential backoff
  and 2s between requests. Raw cache at `data/raw/off_spain_raw.json`; rebuild offline with `--use-cache`.
- [x] data: 1,470 clean products, **29.5% missing Eco-Score** (a149 b182 c218 d246 e241 missing434)
- [x] scripts/train_and_eval.py: **Baseline acc 0.466 / F1 0.436 vs RF acc 0.601 / F1 0.601**
- [x] app/features.py (shared features), app/recommender.py, app/main.py, app/static/index.html, README.md
- [x] smoke_test.py: PASS (example basket 36.1 -> 23.2 kg, -35.7%)
- [x] API endpoints all return 200 (tested via uvicorn)

## Decisions / deviations from blueprint
- Swap engine uses **char_wb 3-5 n-gram TF-IDF** (not word TF-IDF): word TF-IDF gave sim < 0.1 for most meats
  due to Spanish accents/plurals. With chars, 73% of C/D/E items have a match > 0.25. Same-category bonus +0.10.
- Swap candidates must have a **real** A/B grade (never swap to an AI-predicted grade).
- Sample receipt (`build_sample_receipt` in app/main.py) picks real C/D/E products matched by regex,
  prefers ones with a good swap, and asks for MISSING-score items on 3 lines. Receipt text = real product name.
- FastAPI uses `lifespan` instead of deprecated `on_event`.

## TODO (not done yet: next agent please pick up)
1. **Verify UI in a browser** (`uvicorn app.main:app --reload`, open http://127.0.0.1:8000): scanner animation,
   AI-PREDICTED badges, Apply Swap counter animation, Benchmark tab and confusion matrix. Not yet visually checked.
2. **Swap quality is mediocre for meats** (e.g. "Jamón cocido" -> "Paté Finas Hierbas", "Mantequilla" -> "Caprice des Dieux"
   cheese, chocolate cream -> salty crackers). Ideas: restrict candidates to the same `main_category` or shared
   top-level category first, then global fallback; or fetch more A/B meat alternatives (e.g. categories
   `meat-alternatives`, `tofu`, `poultry`, `legumes`) via `--pages 2` so meats have plant-based or poultry swaps.
3. Fetch more data (`python scripts/fetch_data.py --pages 2`, slow due to 503s) to get ~3k products, then retrain.
4. Nice-to-haves: per-item CO2 doughnut chart; RF top features in the Benchmark tab; "export plan" button;
   save the Copilot prompts/outputs for report Appendix 8.
5. Console output of product names on Windows is mojibake in PowerShell (cosmetic; smoke_test reconfigures to UTF-8).
