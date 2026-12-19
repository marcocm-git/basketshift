"""Stream the official global Open Food Facts export into a compact A/B target catalog.

This intentionally downloads the official bulk export (not paginated API scraping),
reads every world-database row, and keeps only named, categorized products with a
real A/B Eco-Score. Those products become the worldwide lower-impact target pool;
Spain's full local catalog remains the source/search catalog for the demo.

Usage: python scripts/fetch_world_candidates.py
Output: data/processed/off_world_ab_candidates.csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "off_world_ab_candidates.csv"
EXPORT_URL = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
TAXONOMY_URL = "https://world.openfoodfacts.org/data/taxonomies/categories.json"
USER_AGENT = "BasketShift/1.0 (global food alternatives; educational project)"

OUTPUT_FIELDS = [
    "code", "product_name", "brands", "categories_tags", "main_category",
    "ingredients_text", "packaging_tags", "ecoscore_grade", "ecoscore_score",
    "nutriscore_grade", "image_small_url", "energy_100g", "fat_100g",
    "saturated_fat_100g", "sugars_100g", "proteins_100g",
]


def _get(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = row.get(key, "")
        if value:
            return value.strip()
    return ""


def _english_category_tags() -> set[str]:
    response = requests.get(TAXONOMY_URL, headers={"User-Agent": USER_AGENT}, timeout=90)
    response.raise_for_status()
    return {key[3:] for key in response.json() if key.startswith("en:")}


def _normalize_tags(value: str, english_tags: set[str]) -> str:
    tags = []
    for raw in value.split(","):
        tag = raw.strip()
        if not tag:
            continue
        if ":" in tag:
            language, tag = tag.split(":", 1)
            if language != "en":
                continue
        if tag in english_tags:
            tags.append(tag)
    return " ".join(dict.fromkeys(tags))


def stream_candidates(url: str, output: Path, timeout: int = 900) -> tuple[int, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    english_tags = _english_category_tags()
    temporary = output.with_suffix(output.suffix + ".tmp")
    seen_codes: set[str] = set()
    scanned = kept = 0
    csv.field_size_limit(50_000_000)

    try:
        with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True,
                          timeout=(30, timeout)) as response:
            response.raise_for_status()
            response.raw.decode_content = False
            compressed_size = response.headers.get("Content-Length", "unknown")
            print(f"Streaming full worldwide OFF export ({compressed_size} compressed bytes)...")
            with gzip.GzipFile(fileobj=response.raw) as zipped:
                text = io.TextIOWrapper(zipped, encoding="utf-8", errors="replace", newline="")
                reader = csv.DictReader(text, delimiter="\t")
                available_fields = set(reader.fieldnames or [])
                missing = {"code", "product_name", "categories_tags"} - available_fields
                if not ({"ecoscore_grade", "environmental_score_grade"} & available_fields):
                    missing.add("environmental_score_grade (or ecoscore_grade)")
                if missing:
                    raise RuntimeError(f"Official export is missing expected columns: {sorted(missing)}")
                with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
                    writer.writeheader()
                    for source in reader:
                        scanned += 1
                        grade = _get(source, "ecoscore_grade", "environmental_score_grade").lower()
                        code = _get(source, "code")
                        name = _get(source, "product_name", "product_name_en")
                        tags = _normalize_tags(_get(source, "categories_tags"), english_tags)
                        if grade not in {"a", "b"} or not code or not name or not tags or code in seen_codes:
                            if scanned % 100_000 == 0:
                                print(f"  scanned {scanned:,} rows; kept {kept:,} A/B candidates", flush=True)
                            continue
                        seen_codes.add(code)
                        main_category = _get(source, "main_category", "main_category_en") or "unknown"
                        if ":" in main_category:
                            main_category = main_category.split(":", 1)[1]
                        writer.writerow({
                            "code": code,
                            "product_name": name,
                            "brands": _get(source, "brands"),
                            "categories_tags": tags,
                            "main_category": main_category,
                            "ingredients_text": _get(source, "ingredients_text", "ingredients_text_en").replace("\n", " "),
                            "packaging_tags": _get(source, "packaging_tags"),
                            "ecoscore_grade": grade,
                            "ecoscore_score": _get(source, "ecoscore_score", "environmental_score_score"),
                            "nutriscore_grade": _get(source, "nutriscore_grade"),
                            "image_small_url": _get(source, "image_small_url"),
                            "energy_100g": _get(source, "energy_100g"),
                            "fat_100g": _get(source, "fat_100g"),
                            "saturated_fat_100g": _get(source, "saturated-fat_100g", "saturated_fat_100g"),
                            "sugars_100g": _get(source, "sugars_100g", "sugars-100g"),
                            "proteins_100g": _get(source, "proteins_100g", "proteins-100g"),
                        })
                        kept += 1
                        if scanned % 100_000 == 0:
                            print(f"  scanned {scanned:,} rows; kept {kept:,} A/B candidates", flush=True)
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    return scanned, kept


def filter_existing_candidates(output: Path) -> int:
    """Strip non-English taxonomy tags from a previously downloaded candidate CSV."""
    english_tags = _english_category_tags()
    temporary = output.with_suffix(output.suffix + ".tmp")
    kept = 0
    with output.open("r", encoding="utf-8-sig", newline="") as source, \
            temporary.open("w", encoding="utf-8-sig", newline="") as destination:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(destination, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for row in reader:
            row["categories_tags"] = " ".join(
                tag for tag in row.get("categories_tags", "").split() if tag in english_tags
            )
            if row["categories_tags"]:
                writer.writerow({field: row.get(field, "") for field in OUTPUT_FIELDS})
                kept += 1
    temporary.replace(output)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=EXPORT_URL, help="official worldwide OFF bulk-export URL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=int, default=900, help="read timeout in seconds")
    parser.add_argument("--filter-existing", action="store_true",
                        help="filter taxonomy tags in an existing extract without downloading the bulk export")
    args = parser.parse_args()

    try:
        if args.filter_existing:
            kept = filter_existing_candidates(args.output)
            print(f"Filtered existing worldwide catalog to {kept:,} products with English OFF category tags")
            return
        scanned, kept = stream_candidates(args.url, args.output, args.timeout)
    except (OSError, requests.RequestException, RuntimeError) as exc:
        sys.exit(f"ERROR: global Open Food Facts import failed: {exc}")
    print(f"Done: scanned {scanned:,} worldwide products; saved {kept:,} real A/B targets to {args.output}")
    print("Source: Open Food Facts global bulk export; data remains under ODbL attribution/share-alike terms.")


if __name__ == "__main__":
    main()
