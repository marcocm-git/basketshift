"""Semantic swap engine + Pareto basket optimizer + missing Eco-Score prediction."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.features import prepare_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "off_spain_clean.csv"
MODEL_PATH = ROOT / "models" / "ecoscore_model.joblib"
SWAP_INDEX_PATH = ROOT / "models" / "swap_index.joblib"

# Agribalyse-inspired tier PROXY (kg CO2e per purchased unit). Not a real LCA value.
CO2_PROXY = {"a": 0.5, "b": 1.2, "c": 2.5, "d": 4.8, "e": 8.5}
GOOD_GRADES = {"a", "b"}
SWAPPABLE = {"c", "d", "e"}
SIM_THRESHOLD = 0.25
SAME_CATEGORY_BONUS = 0.10  # small ranking boost, keeps swaps culinarily sensible

# Coarse food groups used for tiered swap candidate selection. Keys are the real
# main_category values present in the Spanish OFF dataset; items whose main_category
# is not listed here fall straight to the global tier. A swap should prefer a target
# in the SAME main_category, then the same coarse group, then anywhere - so a ham/meat
# never swaps to a dessert when an a/b meat, fish, or plant-protein target exists.
COARSE_CATEGORY = {
    "meats": "animal-protein",
    "hams": "animal-protein",
    "sausages": "animal-protein",
    "poultry": "animal-protein",
    "fishes": "animal-protein",
    "dairies": "dairy",
    "cheeses": "dairy",
    "yogurts": "dairy",
    "plant-based-foods": "plant-based",
    "plant-based-milk-alternatives": "plant-based",
    "legumes": "plant-based",
    "snacks": "snacks-sweets",
    "biscuits": "snacks-sweets",
    "chocolates": "snacks-sweets",
    "rices": "staples",
    "pastas": "staples",
    "breads": "staples",
    "breakfast-cereals": "staples",
}


def _swap_text(df: pd.DataFrame) -> pd.Series:
    # categories x2 + name x3 + truncated ingredients: weights culinary identity over long ingredient lists
    return ((df["categories_tags"] + " ") * 2 + (df["product_name"] + " ") * 3
            + df["ingredients_text"].str[:200]).str.lower()


class BasketShift:
    def __init__(self, data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH):
        self.df = pd.read_csv(data_path, dtype={"code": str}, keep_default_na=False)
        self.df["code"] = self.df["code"].astype(str)
        self.model = joblib.load(model_path)
        self.code_to_idx = {c: i for i, c in enumerate(self.df["code"])}
        self._predict_missing()
        self._build_swap_index()

    # ---------- Model 1: missing Eco-Score prediction ----------
    def _predict_missing(self) -> None:
        self.df["predicted"] = False
        self.df["confidence"] = 1.0
        self.df["effective_grade"] = self.df["ecoscore_grade"]
        mask = self.df["ecoscore_grade"] == "missing"
        if mask.any():
            X = prepare_features(self.df[mask])
            proba = self.model.predict_proba(X)
            classes = self.model.classes_
            self.df.loc[mask, "effective_grade"] = classes[proba.argmax(1)]
            self.df.loc[mask, "confidence"] = proba.max(1).round(3)
            self.df.loc[mask, "predicted"] = True

    # ---------- Model 2: semantic swap index ----------
    def _build_swap_index(self) -> None:
        if SWAP_INDEX_PATH.exists():
            cached = joblib.load(SWAP_INDEX_PATH)
            if cached.get("n_rows") == len(self.df) and cached.get("version") == 2:
                self.vectorizer, self.matrix = cached["vectorizer"], cached["matrix"]
                return
        # Character n-grams are robust to Spanish accents/plurals/typos in OFF data
        # (e.g. "jamón"/"jamon", "quesos"/"queso"); tested: 73% of C/D/E items get a match > 0.25.
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                          min_df=2, max_features=60000, strip_accents="unicode")
        self.matrix = self.vectorizer.fit_transform(_swap_text(self.df))
        SWAP_INDEX_PATH.parent.mkdir(exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "matrix": self.matrix, "n_rows": len(self.df), "version": 2},
                    SWAP_INDEX_PATH)

    # ---------- helpers ----------
    def product(self, code: str) -> dict | None:
        idx = self.code_to_idx.get(str(code))
        return None if idx is None else self._row_dict(idx)

    def _row_dict(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        g = r["effective_grade"]
        return {
            "code": r["code"], "product_name": r["product_name"], "brands": r["brands"],
            "main_category": r["main_category"], "image_small_url": r["image_small_url"],
            "ecoscore_grade": r["ecoscore_grade"], "effective_grade": g,
            "predicted": bool(r["predicted"]), "confidence": float(r["confidence"]),
            "nutriscore_grade": r["nutriscore_grade"], "co2e_kg": CO2_PROXY.get(g, 2.5),
        }

    def search(self, q: str, limit: int = 15) -> list[dict]:
        q = q.strip().lower()
        if not q:
            return []
        hay = (self.df["product_name"] + " " + self.df["brands"]).str.lower()
        idxs = np.where(hay.str.contains(q, regex=False))[0][:limit]
        return [self._row_dict(i) for i in idxs]

    def best_swap(self, code: str) -> dict | None:
        idx = self.code_to_idx.get(str(code))
        if idx is None:
            return None
        src = self.df.iloc[idx]
        if src["effective_grade"] not in SWAPPABLE:
            return None
        # Only swap to products with a REAL a/b grade (no chaining predictions).
        good = self.df["ecoscore_grade"].isin(GOOD_GRADES).values
        cand = np.where(good)[0]
        cand = cand[cand != idx]
        if len(cand) == 0:
            return None

        cand_cat = self.df["main_category"].values[cand]
        src_cat = src["main_category"]
        src_coarse = COARSE_CATEGORY.get(src_cat)

        # Tiered candidate masks, most specific first. We only consider a broader
        # tier when the narrower one has no real a/b match clearing SIM_THRESHOLD,
        # so swaps stay culinarily coherent without lowering the honesty bar.
        same_cat_mask = (cand_cat == src_cat)
        tiers = [("same_category", same_cat_mask)]
        if src_coarse is not None:
            coarse_vec = np.array([COARSE_CATEGORY.get(c) for c in cand_cat])
            tiers.append(("same_coarse", coarse_vec == src_coarse))
        tiers.append(("global", np.ones(len(cand), dtype=bool)))

        sims = cosine_similarity(self.matrix[idx], self.matrix[cand]).ravel()
        for _tier, mask in tiers:
            # Gate candidacy on the RAW cosine threshold FIRST: a tier is only
            # "satisfied" when it holds an above-threshold candidate. The bonus
            # must never pull a sub-threshold candidate past the gate.
            eligible = mask & (sims >= SIM_THRESHOLD)
            if not eligible.any():
                continue
            # Among the already-eligible candidates, SAME_CATEGORY_BONUS only
            # orders ties/ranking so an exact-category target wins over a merely
            # coarse-group one; it is applied after the threshold gate.
            score = np.where(eligible, sims + SAME_CATEGORY_BONUS * same_cat_mask, -np.inf)
            best = int(score.argmax())
            target = self._row_dict(int(cand[best]))
            before = CO2_PROXY[src["effective_grade"]]
            return {"from": self._row_dict(idx), "to": target,
                    "similarity": round(float(sims[best]), 3),
                    "co2_saved": round(before - target["co2e_kg"], 2)}
        # Even the global tier has no match above threshold - stay honest, no swap.
        return None

    # ---------- Pareto basket optimizer ----------
    def analyze_basket(self, codes: list[str], top_k: int = 3) -> dict:
        items = [p for p in (self.product(c) for c in codes) if p]
        total = round(sum(i["co2e_kg"] for i in items), 2)
        swaps = [s for s in (self.best_swap(i["code"]) for i in items) if s and s["co2_saved"] > 0]
        swaps.sort(key=lambda s: s["co2_saved"], reverse=True)
        for s in swaps:
            s["pct_of_basket"] = round(100 * s["co2_saved"] / total, 1) if total else 0
        pareto = swaps[:top_k]
        saved = round(sum(s["co2_saved"] for s in pareto), 2)
        contrib = sorted(items, key=lambda i: i["co2e_kg"], reverse=True)
        top_share = (sum(i["co2e_kg"] for i in contrib[:3]) / total * 100) if total else 0
        return {
            "items": items, "total_co2e_kg": total,
            "pareto_swaps": pareto, "other_swaps": swaps[top_k:],
            "after_co2e_kg": round(total - saved, 2), "co2_saved_kg": saved,
            "reduction_pct": round(100 * saved / total, 1) if total else 0,
            "top3_items_share_pct": round(top_share, 1),
            "co2_proxy_note": "Eco-Score tier proxy (Agribalyse-inspired): a=0.5, b=1.2, c=2.5, d=4.8, e=8.5 kg CO2e/unit",
        }
