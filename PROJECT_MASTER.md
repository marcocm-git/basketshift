# BasketShift — Master Project, Engineering, and Handoff Notes

This is the canonical handoff for the next AI/developer preparing the project report and demo video. Keep the concise install guide in `README.md`; use this document for project context and the verified engineering story. The visual engineering narrative is `reports/engineering_notes.html`.

## Project in one sentence

BasketShift is a Spain-focused grocery-basket demo that predicts missing Open Food Facts Eco-Scores, finds lower-impact compatible alternatives using a worldwide pool of real A/B-scored products, and simulates supermarket filtering and basket allocation as a clearly labeled prototype feature.

## Product scope and honesty boundaries

| Part | What it actually does | Data status |
| --- | --- | --- |
| Search / starting basket | Searches the cleaned Open Food Facts Spain source sample (currently 1,470 products) | Real product records |
| Missing Eco-Score | RandomForest predicts a grade when the source record has no grade | AI estimate, visibly marked |
| Greener target pool | Uses worldwide Open Food Facts export rows with a real A/B Eco-Score | Real records; 408,208 unique additions in the current local catalog |
| Recommendation matching | Requires a specific shared food-type taxonomy tag, acceptable family, and raw cosine >= 0.25 | Real matching logic; imperfect source taxonomy is still possible |
| Supermarkets | Mercadona, Caprabo, Lidl, Aldi, DIA, Suma, Soldi, Alcampo, Carrefour | All offers, prices, stock, delivery, fees, windows, and minimums are simulated |
| Receipt scanning | Loads a pre-built receipt matched to real Spain products | OCR is simulated; do not describe it as camera OCR |
| CO2e display | Maps Eco-Score grade to a fixed tier proxy | Illustrative, not product-level lifecycle assessment |

Never present the supermarket results as actual store data or verified Spanish stock. The planner only demonstrates a customer value proposition; users must check the retailer directly. Worldwide candidates widen the substitution search, but they are not evidence that a suggested brand is sold in Spain.

## Repo map

- `app/main.py` — FastAPI routes, source-catalog search, demo receipt, analysis, store directory and allocation endpoints.
- `app/recommender.py` — missing-score inference, taxonomy-compatible candidate generation, global sparse TF-IDF index, ranking and Pareto basket summary.
- `app/retailers.py` — deterministic simulated offers, retailer delivery metadata and the at-most-three-store allocation search.
- `app/features.py` — shared feature preparation for model training and inference.
- `app/static/index.html` — single-file responsive UI; an animated Basket → Impact & swaps → Shopping split stepper; retailer filter, availability labels, and shopping-plan cards are explicitly marked simulated.
- `scripts/fetch_data.py` — fetch/clean the Spain product sample. `--use-cache` rebuilds from `data/raw/off_spain_raw.json`.
- `scripts/fetch_world_candidates.py` — stream the official worldwide bulk export and keep categorized products with a real A/B Environmental/Eco-Score. `--filter-existing` cleans tags on an already downloaded extract.
- `scripts/train_and_eval.py` — baseline comparison, model retraining, JSON metrics and confusion-matrix generation.
- `tests/` — recommendation/optimizer regressions plus retailer offer/allocation tests.
- `reports/engineering_notes.html` — readable, interactive record of key engineering decisions and learning.

## Data, models, and reproducibility

### Spain source catalog

The cleaned source file is `data/processed/off_spain_clean.csv`. Current size: 1,470 products, 29.5% missing official Eco-Score (grade counts: A 149, B 182, C 218, D 246, E 241, missing 434). The source fetch uses exponential backoff and a delay because Open Food Facts returned HTTP 503s during the earlier run. The saved raw API cache lets the Spain cleaning step run without another API crawl:

```powershell
python scripts/fetch_data.py --use-cache
```

### Worldwide recommendation targets

The official Open Food Facts world export is a compressed bulk dataset, not an API page scrape. The recent import scanned **4,973,947** product rows, retained **408,546** categorized real A/B rows, and after barcode deduplication added **408,208 unique target products** to the 1,470 Spain source products. `data/processed/off_world_ab_candidates.csv` is generated locally and ignored by Git; it was about 164 MB in this environment. It must not be force-added just to make setup convenient. Rebuild it with:

```powershell
python scripts/fetch_world_candidates.py
```

This downloads roughly 1.5 GB compressed (the export changes nightly). The importer only keeps normalized English category IDs from the first-party OFF taxonomy to avoid cross-language label collisions. It extracts only real A/B grades so a model guess is never chained into a greener recommendation. The app header and `GET /api/status` expose whether the worldwide pool is actually loaded.

Open Food Facts data is under ODbL / DbCL terms. Preserve attribution and review share-alike requirements before redistributing any extracted database. The source and importer are the reproducible handoff; avoid committing large data dumps.

### Model and index

The current editor environment was Python 3.14.2 with scikit-learn 1.10.0. The model was freshly trained against the current Spain sample; held-out metrics are baseline accuracy/F1 **0.466 / 0.436**, RandomForest **0.596 / 0.592**. Pickled sklearn models are version-sensitive: if loading raises a tree unpickle `TypeError`, run `python scripts/train_and_eval.py` in the active environment.

`models/swap_index.joblib` is a generated local sparse cache (about 641 MB with the worldwide catalog) and must not be pushed. It is rebuilt from the ignored global candidate extract. The runtime index is float32 and uses product names plus normalized category tags; it does not persist live stock or retailer offers.

The sample receipt is a deterministic simulated stub: it selects real C/D/E products from the Spain source sample, prefers items with a sensible swap, and tries to include missing-score examples. Receipt text is derived from the matched real product name so the OCR demo line and selected product agree. FastAPI uses a lifespan warm-up for data/model/index loading.

### CO2e interpretation

Current Eco-Score tier proxy, kg CO2e per purchased unit: A 0.5, B 1.2, C 2.5, D 4.8, E 8.5. This is a fixed Agribalyse-inspired demonstration mapping, not a product-specific LCA. Keep that qualification in the report/video.

## Recommendation-learning story: the important iteration

The most instructive bug was not “TF-IDF needed more products.” The actual bad results were **jamón → pâté** and **Príncipe chocolate biscuits → savoury crackers** even after the initial global import. Runtime checks showed why:

1. `main_category` was too broad: ham and pâté could both be categorized as `meats`, and the old same-category shortcut declared them compatible without checking product type.
2. Open Food Facts `categories_tags` includes broad ancestors and translated labels. Shared terms such as `pork`, `prepared meats`, or cooked-charcuterie ancestry establish a relationship, not substitutability.
3. A Spanish-only 1,470-product sample had no broad worldwide A/B target variety. Fetching more products through the search API would be both incomplete and a poor fit for OFF rate limits.
4. A similarity score by itself is not a food ontology. A high char-ngram score between related labels does not prove two products can replace one another.

The implemented response was evidence-led:

- Stream the complete official OFF world export; keep products with real A/B grades as greener target candidates, normalize to official English category IDs, and deduplicate by barcode.
- Keep Spain sample products as search/basket sources. Use the worldwide extract only to broaden target candidates.
- Remove “same `main_category` means substitutable.” Require shared specific product-type evidence; broad taxonomy ancestors do not qualify. Reject sweet/savoury snack conflicts and non-food products, then limit cross-category choices to known coarse food families. There is intentionally **no unrestricted global fallback**.
- Keep the raw similarity threshold at 0.25 and apply the same-category bonus only after eligibility; never use predicted A/B targets.
- Cache the per-product answer and use a sparse float32 matrix so worldwide coverage is practical rather than an O(all-products) text rescan for each basket item.

Verified live examples after the worldwide catalog was loaded:

- Jamón cocido now chooses a different ham (current sample: `Serranoschinken`), not pâté or a pork roast sharing only broad prepared-meat ancestry.
- Príncipe chocolate biscuits choose chocolate/hazelnut cookies, not savoury crackers.
- The butter/light-butter sample receives a dairy/spread-type alternative when a compatible real A/B target clears the threshold; otherwise returning no swap is preferable to a fake equivalence.

The lesson for the report: when recommendations look plausible in embeddings but wrong to a person, improve the candidate ontology/eligibility gate before blindly increasing a text-similarity weight. More data helps coverage; structural constraints protect quality.

## Supermarket value-add (prototype, not a retailer integration)

The latest UI has an optional retailer filter for source-catalog search and a “Build shopping split” action. The planner uses deterministic SHA-256-derived sample availability/prices for the nine requested chains, compares item totals plus eligible delivery fees, and uses at most three stores (ties favor fewer stops). Each retailer record includes a simulated delivery flag/window, fee, and minimum-order threshold. The UI shows per-store items, subtotals, delivery eligibility/shortfall, fee, and estimated total.

No scraper, retailer API, postal-code service, store location, basket quantity, or live price feed exists. The simulated availability is not a claim of national coverage; the fee/window values are illustrative placeholders. Keep the “simulated/demo” disclosure visible anywhere this feature is discussed.

## Local run and verification

From the repository root, with dependencies installed and both data files present:

```powershell
python scripts/train_and_eval.py
python -m pytest tests/ -q
python smoke_test.py
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

If the parent project virtual environment is selected, PowerShell can invoke it explicitly as `& '..\.venv\Scripts\python.exe' <script-or-module>`. The active web UI is `http://127.0.0.1:8000`.

### API additions

- `GET /api/stores` — simulated supermarket directory and delivery settings.
- `GET /api/search?q=leche&store_id=carrefour` — Spain source-catalog search, optionally filtered to simulated retailer availability.
- `POST /api/allocate-basket` with `{"codes": ["..."]}` — simulated final-list allocation.
- Existing `/api/analyze-basket`, `/api/sample-receipt`, `/api/status`, `/api/benchmark` remain.

Tests cover specific taxonomy regressions, global candidate presence, true A/B targets, Pareto math, deterministic store offers, the complete retailer directory, split optimization, and delivery fee/minimum handling. Current verification after the retailer addition: `python -m pytest tests/ -q` — **16 passed**; `python smoke_test.py` — **PASS**, with 409,678 recommender products loaded.

The earlier UI check used in-process HTTP and static DOM/JS analysis rather than a full browser automation pass. Before a public demo, manually verify the live browser behavior and responsive layout.

## Documentation cleanup and next-agent brief

`README.md` is the setup page. This file is the canonical master context. The duplicate/stale `HANDOFF.md` and `reports/engineering_notes.md` should be removed after their useful points are represented here and in the retained `reports/engineering_notes.html`. Keep the HTML and extend it with the worldwide-taxonomy learning, demo retailer simulation, and fresh verification results.

For report/video work, tell the story in this order: (1) real problem and honest metrics; (2) model and CO2 proxy limits; (3) the concrete ham/pâté and sweet/savoury failure; (4) taxonomy + official global export fix and live corrected examples; (5) supermarket splitting as explicitly simulated customer-value prototype; (6) limitations and next real-data integrations. Do not claim real retailer availability, production OCR, or product-level CO2 measurement.

## Git/push safety

Branch is `main`, remote is `origin` (`marcocm-git/basketshift`). Review `git status` before commit: the working tree already contained local data/model/report updates from the global-data work. Never stage the 164 MB generated world extract or the 641 MB swap index. Remove the generated index from version control and ignore it before pushing; the app can rebuild it from the fetched world extract. Push source/docs/tests and reasonably sized intended artifacts only. Keep the current user-approved UI direction; do not revert the warm-paper redesign.

## v1.1 changes (21 December 2026)

The sections above describe the 20 December build. This section records what changed afterwards and the current verified numbers.

| Decision or change | Reason | Effect |
| --- | --- | --- |
| Added repeated 5-fold cross-validation and a logistic-regression comparison (`scripts/train_and_eval.py`, Model tab) | The headline score rested on one 208-product split, which moves by half a point with the scikit-learn version alone | RandomForest 0.573 ± 0.028 accuracy / 0.568 macro-F1 vs. baseline 0.426 / 0.405 over 15 splits; it won all 15. Logistic regression: 0.526. Holdout: 0.591 / 0.588 |
| Pinned scikit-learn to 1.9.1 on Python 3.11+ and re-saved the model with it; the app retrains the model itself if it still cannot be loaded | A cold-start run on a clean clone (Python 3.11) crashed at startup: the model had been saved with 1.10.0, and the README's manual fix used a `python` command macOS does not have | A fresh clone starts from the launcher with no manual steps; confirmed on Python 3.11.1 and 3.15.3. An environment created before the pin should delete `.venv` once |
| Search ignores accents | `jamon` returned 11 products, `jamón` 72 | Both return the same 82 products |
| "Run Pareto Optimizer" moves on to step 2, the plane animation plays on that press, the button sits in the basket header and a "Continue" button sits under the basket list | The button ran the analysis but left the user on step 1, and the animation played during the receipt scan | The three-step flow can be followed with visible buttons |
| Each swap shows the product-type tags the two products share | Makes the taxonomy gate visible to the user | `why.shared_tags` in the API and a line on each swap card |

Current verification (macOS, worldwide catalog loaded, 408,438 unique additions from a 21 December import of 4,977,482 rows): `pytest tests/ -q` gives 21 passed (20 passed, 1 skipped without the optional catalog); `smoke_test.py` gives PASS with 409,908 recommender products.

Still true: supermarket data, receipt OCR and the CO2e figures are simulated or proxy values, as described above.
