# BasketShift — Pareto Grocery Carbon Optimizer & Missing Eco-Score Predictor

AI grocery basket optimizer for shoppers in Spain. It predicts **missing Eco-Scores** with ML and finds the **2–3 swaps** that cut the most CO2e from a weekly basket.

## Quickstart (≈2 min)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_data.py        # real Open Food Facts Spain data -> data/processed/off_spain_clean.csv
python scripts/train_and_eval.py    # baseline vs RandomForest -> models/, reports/
python smoke_test.py                # end-to-end PASS/FAIL (exit 0 on success)
uvicorn app.main:app --reload       # open http://127.0.0.1:8000
```
Use `python scripts/fetch_data.py --pages 2` to fetch more data, or `--use-cache` to rebuild from the cached raw JSON without network access.

## Real vs. Simulated
| Component | Status |
|---|---|
| Open Food Facts Spain data (API, cleaned) | **REAL** |
| Eco-Score predictor (TF-IDF + StandardScaler + RandomForest), benchmarked vs per-category majority baseline | **REAL** |
| Semantic swap engine (TF-IDF + cosine similarity, threshold 0.25) | **REAL** |
| Pareto basket optimizer (rank swaps by CO2 saved) | **REAL** |
| Receipt OCR scanner | **SIMULATED** (stub: animation + pre-built receipt mapped to real OFF products; badged in UI) |

**CO2e proxy:** Eco-Score tiers map to an Agribalyse-inspired proxy (A=0.5, B=1.2, C=2.5, D=4.8, E=8.5 kg CO2e/unit). It is not a product-level LCA.

## Structure
```
scripts/fetch_data.py      data download + cleaning
scripts/train_and_eval.py  baseline + model training, metrics, confusion matrix
app/features.py            shared feature preparation
app/recommender.py         missing-score prediction, semantic swaps, Pareto optimizer
app/main.py                FastAPI: /, /api/search, /api/sample-receipt, /api/analyze-basket, /api/benchmark
app/static/index.html      single-file UI (Tailwind + Chart.js CDN)
smoke_test.py              end-to-end test
```

## API
- `GET /api/search?q=queso`
- `GET /api/sample-receipt`
- `POST /api/analyze-basket` body `{"codes": ["8410...", "..."]}`
- `GET /api/benchmark`

Data © Open Food Facts contributors, ODbL.
