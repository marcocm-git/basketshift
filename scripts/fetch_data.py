"""Fetch & clean a real Open Food Facts (Spain) subset.

Usage:  python scripts/fetch_data.py [--pages 20]
Output: data/raw/off_spain_raw.json, data/processed/off_spain_clean.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_PATH = RAW_DIR / "off_spain_raw.json"
CLEAN_PATH = PROC_DIR / "off_spain_clean.csv"

SEARCH_URL = "https://world.openfoodfacts.org/cgi/search.pl"
HEADERS = {"User-Agent": "BasketShift/1.0 (PAIBS hackathon student project)"}

# Diverse categories so the swap engine has realistic substitutes.
CATEGORIES = [
    "dairies", "cheeses", "yogurts", "meats", "sausages", "hams", "poultry",
    "fishes", "snacks", "biscuits", "chocolates", "beverages", "plant-based-foods",
    "plant-based-milk-alternatives", "pastas", "rices", "legumes", "breads",
    "breakfast-cereals", "vegetable-oils", "canned-foods", "frozen-foods",
]

FIELDS = [
    "code", "product_name", "brands", "categories_tags", "main_category",
    "ingredients_text", "packaging_tags", "ecoscore_grade", "ecoscore_score",
    "nutriscore_grade", "nutriments", "image_small_url",
]
NUTRIENTS = ["energy_100g", "fat_100g", "saturated_fat_100g", "sugars_100g", "proteins_100g"]
OFF_NUTRIENT_KEYS = {
    "energy_100g": "energy_100g",
    "fat_100g": "fat_100g",
    "saturated_fat_100g": "saturated-fat_100g",
    "sugars_100g": "sugars_100g",
    "proteins_100g": "proteins_100g",
}


def progress(i: int, total: int, label: str = "") -> None:
    width = 30
    done = int(width * i / total)
    sys.stdout.write(f"\r[{'#' * done}{'.' * (width - done)}] {i}/{total} {label:<40}")
    sys.stdout.flush()


def fetch_page(category: str, page: int, page_size: int = 100, retries: int = 5) -> list[dict]:
    """OFF returns 503 when rate-limited: back off exponentially (honouring Retry-After)."""
    params = {
        "action": "process",
        "tagtype_0": "countries", "tag_contains_0": "contains", "tag_0": "spain",
        "tagtype_1": "categories", "tag_contains_1": "contains", "tag_1": category,
        "json": 1, "page_size": page_size, "page": page,
        "fields": ",".join(FIELDS),
    }
    for attempt in range(retries):
        try:
            r = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=30)
            if r.status_code in (429, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code} (OFF rate limit / overloaded)")
            r.raise_for_status()
            return r.json().get("products", [])
        except Exception as exc:  # noqa: BLE001
            wait = 3 * (2 ** attempt)
            sys.stdout.write(f"\n  ! {category} p{page}: {str(exc)[:60]} -> retry {attempt + 1}/{retries} in {wait}s")
            time.sleep(wait)
    sys.stdout.write(f"\n  x {category} p{page}: giving up\n")
    return []


def fetch_all(pages_per_category: int) -> list[dict]:
    products: list[dict] = []
    jobs = [(c, p) for c in CATEGORIES for p in range(1, pages_per_category + 1)]
    for i, (cat, page) in enumerate(jobs, 1):
        progress(i, len(jobs), f"{cat} p{page} ({len(products)} items)")
        for prod in fetch_page(cat, page):
            prod["_query_category"] = cat
            products.append(prod)
        time.sleep(2.0)  # polite rate limiting (OFF search API allows ~10 req/min)
    print()
    return products


def flatten(products: list[dict]) -> pd.DataFrame:
    rows = []
    for p in products:
        n = p.get("nutriments") or {}
        row = {
            "code": str(p.get("code", "")).strip(),
            "product_name": (p.get("product_name") or "").strip(),
            "brands": p.get("brands") or "",
            "categories_tags": " ".join(
                t.split(":", 1)[1] for t in (p.get("categories_tags") or [])
                if t.startswith("en:")
            ),
            "main_category": (p.get("main_category") or p.get("_query_category") or "unknown").split(":", 1)[-1],
            "ingredients_text": (p.get("ingredients_text") or "").replace("\n", " "),
            "packaging_tags": " ".join(t.split(":", 1)[-1] for t in (p.get("packaging_tags") or [])),
            "ecoscore_grade": p.get("ecoscore_grade"),
            "ecoscore_score": p.get("ecoscore_score"),
            "nutriscore_grade": p.get("nutriscore_grade") or "",
            "image_small_url": p.get("image_small_url") or "",
        }
        for col, key in OFF_NUTRIENT_KEYS.items():
            row[col] = n.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["product_name"].astype(str).str.len() > 0]
    df = df[df["code"].astype(str).str.len() > 0]
    df = df.drop_duplicates(subset="code")
    g = df["ecoscore_grade"].astype(str).str.lower().str.strip()
    df["ecoscore_grade"] = g.where(g.isin(list("abcde")), "missing")
    for col in NUTRIENTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    df["ecoscore_score"] = pd.to_numeric(df["ecoscore_score"], errors="coerce")
    for col in ["brands", "categories_tags", "main_category", "ingredients_text",
                "packaging_tags", "nutriscore_grade", "image_small_url"]:
        df[col] = df[col].fillna("").astype(str)
    return df.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=1, help="pages (x100) per category")
    ap.add_argument("--use-cache", action="store_true", help="reuse data/raw/off_spain_raw.json")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    if args.use_cache and RAW_PATH.exists():
        products = json.loads(RAW_PATH.read_text(encoding="utf-8"))
        print(f"Loaded {len(products)} cached raw products")
    else:
        print(f"Fetching OFF Spain: {len(CATEGORIES)} categories x {args.pages} page(s)...")
        products = fetch_all(args.pages)
        RAW_PATH.write_text(json.dumps(products, ensure_ascii=False), encoding="utf-8")

    if not products:
        sys.exit("ERROR: no products fetched. Check your internet connection / OFF API status.")

    df = clean(flatten(products))
    df.to_csv(CLEAN_PATH, index=False)

    missing = (df["ecoscore_grade"] == "missing").mean() * 100
    print("\n=== OFF Spain clean dataset ===")
    print(f"Saved:              {CLEAN_PATH.relative_to(ROOT)}")
    print(f"Total rows:         {len(df)}")
    print(f"Missing Eco-Score:  {missing:.1f}%")
    print("Grade distribution:")
    print(df["ecoscore_grade"].value_counts().to_string())


if __name__ == "__main__":
    main()
