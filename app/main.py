"""BasketShift FastAPI backend.  Run: uvicorn app.main:app --reload"""
from __future__ import annotations

import json
import random
import re
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.recommender import BasketShift
from app.retailers import STORE_BY_ID, get_product_offers, list_stores, plan_basket

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
REPORTS = ROOT / "reports"

@lru_cache(maxsize=1)
def engine() -> BasketShift:
    return BasketShift()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine()  # warm up: load data, model, swap index
    print("\nBasketShift is ready. Open the address shown below in your browser.\n", flush=True)
    yield


app = FastAPI(title="BasketShift", version="1.0", lifespan=lifespan)
REPORTS.mkdir(exist_ok=True)
app.mount("/reports", StaticFiles(directory=REPORTS), name="reports")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class BasketRequest(BaseModel):
    codes: list[str]


# Four simulated receipt baskets. Each uses one product from each selected
# category, avoiding repeated deli meats, dairy, staples, or snack categories.
RECEIPT_PROFILES = {
    "mercado": ("Mercado", ("hams", "fishes", "cheeses", "rices", "chocolates", "vegetable-oils", "canned-foods", "plant-based-foods")),
    "despensa": ("Despensa", ("poultry", "fishes", "plant-based-milk-alternatives", "pastas", "biscuits", "vegetable-oils", "canned-foods", "plant-based-foods")),
    "familiar": ("Familiar", ("meats", "fishes", "dairies", "rices", "snacks", "vegetable-oils", "canned-foods", "plant-based-foods")),
    "merienda": ("Merienda", ("sausages", "fishes", "cheeses", "breakfast-cereals", "chocolates", "vegetable-oils", "canned-foods", "plant-based-foods")),
}
RECEIPT_PROFILE_IDS = tuple(RECEIPT_PROFILES)
NON_FOOD = r"limpiador|crema facial|champ|gel |desodorante|jabon"
# A sample-receipt item should showcase a close match: high text similarity and the
# same flavour (a chocolate product paired with a plain one is not a like-for-like swap).
CLOSE_MATCH_SIMILARITY = 0.65
CHOCOLATE = r"choco|cacao|cocoa|kakao"


def _strip_accents(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


@lru_cache(maxsize=4)
def build_sample_receipt(profile_id: str) -> list[dict]:
    """Pick eight varied REAL OFF Spain products for one simulated receipt profile.

    Selects high-impact (C/D/E) items, preferring those whose best swap is a close
    match (see CLOSE_MATCH_SIMILARITY), then items with no swap, then looser matches.
    Targets two missing Eco-Scores so the live ML predictor is exercised in the demo.
    """
    if profile_id not in RECEIPT_PROFILES:
        raise ValueError(f"Unknown receipt profile: {profile_id}")
    bs = engine()
    df = bs.df.iloc[:bs.local_catalog_count]
    name = df["product_name"].str.lower().map(_strip_accents)
    used: set[str] = set()
    lines: list[dict] = []
    missing_selected = 0
    categories = RECEIPT_PROFILES[profile_id][1]
    for category in categories:
        m = df[(df["main_category"] == category) & ~name.str.contains(NON_FOOD, regex=True)
               & ~df["code"].isin(used) & df["effective_grade"].isin(["c", "d", "e"])]
        if m.empty:
            continue
        want_missing = missing_selected < 2
        if want_missing:
            missing_candidates = m[m["ecoscore_grade"] == "missing"]
            candidates = missing_candidates if not missing_candidates.empty else m
        else:
            known_candidates = m[m["ecoscore_grade"] != "missing"]
            candidates = known_candidates if not known_candidates.empty else m
        scored: list[tuple[tuple[int, float, float], str, str]] = []
        for code, grade in zip(candidates["code"], candidates["ecoscore_grade"]):
            swap = bs.best_swap(code)
            if swap is None:
                rank = 1
            else:
                same_flavour = (bool(re.search(CHOCOLATE, _strip_accents(swap["from"]["product_name"]).lower()))
                                == bool(re.search(CHOCOLATE, _strip_accents(swap["to"]["product_name"]).lower())))
                rank = 2 if swap["similarity"] >= CLOSE_MATCH_SIMILARITY and same_flavour else 0
            key = (rank, swap["co2_saved"] if swap else 0, swap["similarity"] if swap else 0)
            scored.append((key, code, grade))
        scored.sort(reverse=True)
        top_rank = scored[0][0][0]
        _, best, best_grade = random.choice([item for item in scored if item[0][0] == top_rank][:3])
        if best_grade == "missing":
            missing_selected += 1
        used.add(best)
        p = bs.product(best)
        # Receipt text derived from the matched real product so label and item always agree.
        lines.append({"receipt_line": _strip_accents(p["product_name"]).upper()[:24], "product": p})
    return lines


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/search")
def search(q: str = "", limit: int = 15, store_id: str | None = None) -> list[dict]:
    if store_id and store_id not in STORE_BY_ID:
        raise HTTPException(422, f"Unknown supermarket: {store_id}")
    target_limit = min(max(limit, 1), 50)
    results = engine().search(q, limit=min(target_limit * 12, 2000), source_only=True)
    matches = []
    for product in results:
        offers = get_product_offers(product)
        if store_id and not any(offer["store_id"] == store_id for offer in offers):
            continue
        product["store_offers"] = offers
        product["simulated_store_count"] = len(offers)
        product["lowest_simulated_price_eur"] = min(
            (offer["price_eur"] for offer in offers), default=None,
        )
        matches.append(product)
        if len(matches) >= target_limit:
            break
    return matches


@app.get("/api/stores")
def stores() -> list[dict]:
    return list_stores()


@app.get("/api/status")
def status() -> dict:
    bs = engine()
    return {
        "source_catalog": "Open Food Facts Spain sample",
        "source_products": bs.local_catalog_count,
        "worldwide_target_catalog": "Open Food Facts global bulk export",
        "worldwide_target_products": bs.world_candidate_count,
        "worldwide_catalog_loaded": bs.world_candidate_count > 0,
    }


@app.get("/api/sample-receipt")
def sample_receipt(exclude: str | None = None) -> dict:
    """Return a randomized receipt profile, avoiding the last one when requested."""
    choices = [profile_id for profile_id in RECEIPT_PROFILE_IDS if profile_id != exclude]
    profile_id = random.choice(choices or list(RECEIPT_PROFILE_IDS))
    lines = build_sample_receipt(profile_id)
    return {"store": "SUPERMERCADO DEMO - MADRID", "receipt_id": profile_id,
            "receipt_name": RECEIPT_PROFILES[profile_id][0], "simulated_ocr": True, "lines": lines,
            "codes": [l["product"]["code"] for l in lines]}


@app.post("/api/analyze-basket")
def analyze(req: BasketRequest) -> dict:
    if not req.codes:
        raise HTTPException(400, "Basket is empty")
    return engine().analyze_basket(req.codes)


@app.post("/api/allocate-basket")
def allocate_basket(req: BasketRequest) -> dict:
    if not req.codes:
        raise HTTPException(400, "Basket is empty")
    codes = list(dict.fromkeys(req.codes))
    products = [engine().product(code) for code in codes]
    missing = [code for code, product in zip(codes, products) if product is None]
    if missing:
        raise HTTPException(404, f"Products not found: {', '.join(missing)}")
    try:
        return plan_basket([product for product in products if product is not None])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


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
