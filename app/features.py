"""Shared feature preparation (used by training and inference)."""
from __future__ import annotations

import pandas as pd

NUMERIC = ["energy_100g", "fat_100g", "saturated_fat_100g", "sugars_100g", "proteins_100g"]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["text"] = (df["ingredients_text"].fillna("").astype(str) + " "
                   + df["categories_tags"].fillna("").astype(str)).str.lower()
    out["packaging_tags"] = df["packaging_tags"].fillna("").astype(str).str.lower()
    for c in NUMERIC:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    out["main_category"] = df["main_category"].fillna("unknown").astype(str)
    out["product_name"] = df["product_name"].fillna("").astype(str)
    return out
