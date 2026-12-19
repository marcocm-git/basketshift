"""BasketShift FastAPI backend.  Run: uvicorn app.main:app --reload"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.recommender import BasketShift

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
REPORTS = ROOT / "reports"

@lru_cache(maxsize=1)
def engine() -> BasketShift:
    return BasketShift()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine()  # warm up: load data, model, swap index
    yield


app = FastAPI(title="BasketShift", version="1.0", lifespan=lifespan)
REPORTS.mkdir(exist_ok=True)
app.mount("/reports", StaticFiles(directory=REPORTS), name="reports")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class BasketRequest(BaseModel):
    codes: list[str]


# Typical Spanish supermarket receipt lines -> keyword to match in OFF Spain data.
# (receipt text, regex on accent-stripped product name, prefer an item with MISSING Eco-Score?)
RECEIPT_LINES = [
    ("JAMON SERRANO 150G", r"\bjamon\b", False),
    ("QUESO CURADO", r"\bqueso\b", True),
    ("CHORIZO EXTRA", r"\bchorizo\b", False),
    ("CARNE PICADA VACUNO", r"\b(?:carne|vacuno|ternera|hamburguesa|burger)\b", True),
    ("PATATAS FRITAS", r"\b(?:patatas|chips)\b", False),
    ("CHOCOLATE NEGRO", r"\bchocolate\b", False),
    ("MANTEQUILLA", r"\bmantequilla\b", False),
    ("YOGUR GRIEGO", r"\byogur", True),
    ("SALCHICHAS", r"\b(?:salchicha|frankfurt)", False),
    ("ATUN EN ACEITE", r"\batun\b", False),
]
NON_FOOD = r"limpiador|crema facial|champ|gel |desodorante|jabon"


def _strip_accents(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def build_sample_receipt() -> list[dict]:
    """Deterministically pick 8 REAL OFF Spain products for the simulated receipt.
    Picks high-impact (C/D/E) items, preferring ones with a sensible lower-impact swap, and
    deliberately includes 2-3 products MISSING an Eco-Score so the live ML predictor triggers."""
    bs = engine()
    df = bs.df
    name = df["product_name"].str.lower().map(_strip_accents)
    used: set[str] = set()
    lines: list[dict] = []
    for label, pattern, want_missing in RECEIPT_LINES:
        if len(lines) >= 8:
            break
        m = df[name.str.contains(pattern, regex=True) & ~name.str.contains(NON_FOOD, regex=True)
               & ~df["code"].isin(used) & df["effective_grade"].isin(["c", "d", "e"])]
        if m.empty:
            continue
        best, best_key = None, None
        for code, grade in zip(m["code"].head(60), m["ecoscore_grade"].head(60)):
            swap = bs.best_swap(code)
            key = (swap is not None, (grade == "missing") == want_missing,
                   swap["co2_saved"] if swap else 0, swap["similarity"] if swap else 0)
            if best_key is None or key > best_key:
                best, best_key = code, key
        used.add(best)
        p = bs.product(best)
        # Receipt text derived from the matched real product so label and item always agree.
        lines.append({"receipt_line": _strip_accents(p["product_name"]).upper()[:24] or label, "product": p})
    return lines


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/search")
def search(q: str = "", limit: int = 15) -> list[dict]:
    return engine().search(q, limit=min(limit, 50))


@app.get("/api/sample-receipt")
def sample_receipt() -> dict:
    lines = build_sample_receipt()
    return {"store": "SUPERMERCADO DEMO - MADRID", "simulated_ocr": True, "lines": lines,
            "codes": [l["product"]["code"] for l in lines]}


@app.post("/api/analyze-basket")
def analyze(req: BasketRequest) -> dict:
    if not req.codes:
        raise HTTPException(400, "Basket is empty")
    return engine().analyze_basket(req.codes)


@app.get("/api/product/{code}")
def product(code: str) -> dict:
    p = engine().product(code)
    if not p:
        raise HTTPException(404, "Product not found")
    return p


@app.get("/api/benchmark")
def benchmark() -> dict:
    path = REPORTS / "benchmark_results.json"
    if not path.exists():
        raise HTTPException(404, "Run scripts/train_and_eval.py first")
    return json.loads(path.read_text(encoding="utf-8"))
