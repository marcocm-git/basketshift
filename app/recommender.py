"""Semantic swap engine + Pareto basket optimizer + missing Eco-Score prediction."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import vstack

from app.features import prepare_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "off_spain_clean.csv"
WORLD_CANDIDATES_PATH = ROOT / "data" / "processed" / "off_world_ab_candidates.csv"
MODEL_PATH = ROOT / "models" / "ecoscore_model.joblib"
SWAP_INDEX_PATH = ROOT / "models" / "swap_index.joblib"

# Agribalyse-inspired tier PROXY (kg CO2e per purchased unit). Not a real LCA value.
CO2_PROXY = {"a": 0.5, "b": 1.2, "c": 2.5, "d": 4.8, "e": 8.5}
GOOD_GRADES = {"a", "b"}
SWAPPABLE = {"c", "d", "e"}
SIM_THRESHOLD = 0.25
SAME_CATEGORY_BONUS = 0.10  # small ranking boost, keeps swaps culinarily sensible

# Coarse groups are ranking tiers only. Every candidate must share a specific
# product-type tag; broad taxonomy ancestry and main_category are not enough.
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
    "chocolate-milks": "dairy", "cow-milks": "dairy", "skimmed-milks": "dairy",
    "dairy-drinks": "dairy", "milks": "dairy",
    "turkeys": "animal-protein", "raw-cured-ham": "animal-protein",
    "pork-roasts": "animal-protein", "pork-fat": "animal-protein",
    "chicken-heart": "animal-protein", "chicken-breasts": "animal-protein",
    "roast-chicken": "animal-protein", "chicken-nuggets": "animal-protein",
    "sausage-from-savoy": "animal-protein",
    "seitan": "plant-based", "soy-based-drinks": "plant-based",
    "biscottes-pauvres-en-sel": "staples",
}

# Open Food Facts categories_tags includes taxonomy ancestors as well as product
# types. These broad ancestors describe related foods, not interchangeable ones.
NON_SUBSTITUTE_ANCESTORS = {
    "meats-and-their-products", "meats", "pork", "pork-and-its-products",
    "prepared-meats", "prepared-pork-meats", "plant-based-foods",
    "plant-based-foods-and-beverages", "snacks", "sweet-snacks",
    "salty-snacks", "biscuits-and-cakes", "biscuits-and-crackers",
    "cereals-and-their-products", "cereals-and-potatoes",
    "charcuteries-diverses", "spreads", "seafood", "fishes-and-their-products",
    "dairies", "milk-and-dairy-products", "beverages", "foods",
    "chicken-and-its-products", "chickens", "poultries", "prepared-poultry-meats",
    "cooked-charcuterie", "cooked-pork-charcuterie",
}

CONTRASTING_ROLES = (("sweet-snacks", "salty-snacks"),)
NON_FOOD_PRODUCT = re.compile(
    r"cleanser|cleaning milk|leche limpiadora|limpiador|shampoo|champ[uú]|"
    r"body wash|gel de ducha|detergent|toothpaste|deodorant|cosmetic|makeup",
    re.IGNORECASE,
)


def _load_model(model_path: Path):
    """Load the saved model, rebuilding it when this scikit-learn cannot read it.

    A pickled model only loads under the scikit-learn version that wrote it, so a
    fresh install on another Python version would otherwise crash at startup.
    """
    try:
        return joblib.load(model_path)
    except Exception as exc:  # noqa: BLE001 - unpickling fails with several error types
        import subprocess
        import sys
        print("\nBasketShift is rebuilding its Eco-Score model for this Python setup.\n"
              "This happens once and takes about 30 seconds. Nothing is wrong: the saved model was\n"
              f"written by a different scikit-learn version ({type(exc).__name__}). Progress:\n", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_and_eval.py")], check=True)
        return joblib.load(model_path)


def _swap_text(df: pd.DataFrame) -> pd.Series:
    # Keep index text bounded for the 400k+ worldwide target catalog. Product
    # taxonomy and names are more discriminative for substitution than long
    # ingredient lists, which otherwise dominate the sparse char-gram index.
    return ((df["categories_tags"] + " ") * 2 + (df["product_name"] + " ") * 3).str.lower()


def _fold(text: str) -> str:
    """Lowercase and drop accents so 'jamon' matches 'Jamón'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


class BasketShift:
    def __init__(self, data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH):
        local_df = pd.read_csv(data_path, dtype={"code": str}, keep_default_na=False)
        self.local_catalog_count = len(local_df)
        self.world_candidate_count = 0
        if WORLD_CANDIDATES_PATH.exists():
            world_df = pd.read_csv(WORLD_CANDIDATES_PATH, dtype={"code": str}, keep_default_na=False)
            local_df = pd.concat([local_df, world_df], ignore_index=True)
            local_df = local_df.drop_duplicates(subset="code", keep="first").reset_index(drop=True)
            self.world_candidate_count = len(local_df) - self.local_catalog_count
        self.df = local_df
        self.df["code"] = self.df["code"].astype(str)
        self.df["main_category"] = self.df["main_category"].astype(str).str.split(":").str[-1]
        self._category_tag_sets = [
            frozenset(str(tags).split()) for tags in self.df["categories_tags"]
        ]
        self.model = _load_model(model_path)
        self.code_to_idx = {c: i for i, c in enumerate(self.df["code"])}
        self._best_swap_cache: dict[str, dict | None] = {}
        self._predict_missing()
        self._build_taxonomy_lookup()
        self._build_swap_index()
        self._search_text = (self.df["product_name"] + " " + self.df["brands"]).map(_fold)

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
        signature = "|".join(
            f"{path.name}:{path.stat().st_size}:{path.stat().st_mtime_ns}"
            for path in (DATA_PATH, WORLD_CANDIDATES_PATH) if path.exists()
        )
        if SWAP_INDEX_PATH.exists():
            cached = joblib.load(SWAP_INDEX_PATH)
            if (cached.get("n_rows") == len(self.df) and cached.get("version") == 5
                    and cached.get("dataset_signature") == signature):
                self.vectorizer, self.matrix = cached["vectorizer"], cached["matrix"]
                return
        # Character n-grams are robust to Spanish accents/plurals/typos in OFF data
        # (e.g. "jamón"/"jamon", "quesos"/"queso"); tested: 73% of C/D/E items get a match > 0.25.
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                          min_df=2, max_features=60000, strip_accents="unicode",
                          dtype=np.float32)
        self.vectorizer.fit(_swap_text(self.df.iloc[:self.local_catalog_count]))
        matrix_parts = []
        batch_size = 50_000
        for start in range(0, len(self.df), batch_size):
            stop = min(start + batch_size, len(self.df))
            matrix_parts.append(self.vectorizer.transform(_swap_text(self.df.iloc[start:stop])))
            print(f"Building global swap index: {stop:,}/{len(self.df):,}", flush=True)
        self.matrix = vstack(matrix_parts, format="csr", dtype=np.float32)
        SWAP_INDEX_PATH.parent.mkdir(exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "matrix": self.matrix,
                     "n_rows": len(self.df), "version": 5,
                     "dataset_signature": signature}, SWAP_INDEX_PATH)

    def _build_taxonomy_lookup(self) -> None:
        """Index real A/B targets by specific OFF taxonomy tags for fast matching."""
        good = self.df["ecoscore_grade"].isin(GOOD_GRADES).values
        food_names = ~self.df["product_name"].str.contains(NON_FOOD_PRODUCT, na=False).values
        self._good_candidate_indices = np.where(good & food_names)[0]
        tag_to_indices: dict[str, list[int]] = {}
        role_to_indices: dict[str, list[int]] = {}
        role_tags = {tag for pair in CONTRASTING_ROLES for tag in pair}
        for idx in self._good_candidate_indices:
            tags = self._category_tag_sets[int(idx)]
            for tag in tags - NON_SUBSTITUTE_ANCESTORS:
                tag_to_indices.setdefault(tag, []).append(int(idx))
            for tag in tags & role_tags:
                role_to_indices.setdefault(tag, []).append(int(idx))
        self._specific_tag_to_indices = tag_to_indices
        self._role_tag_to_indices = role_to_indices

    def _compatible_candidate_indices(self, source_idx: int) -> np.ndarray:
        """Return real A/B products sharing a specific type tag, excluding role conflicts."""
        source_tags = self._category_tag_sets[source_idx]
        possible: set[int] = set()
        for tag in source_tags - NON_SUBSTITUTE_ANCESTORS:
            possible.update(self._specific_tag_to_indices.get(tag, ()))
        for sweet, salty in CONTRASTING_ROLES:
            if sweet in source_tags:
                possible.difference_update(self._role_tag_to_indices.get(salty, ()))
            if salty in source_tags:
                possible.difference_update(self._role_tag_to_indices.get(sweet, ()))
        possible.discard(source_idx)
        return np.fromiter(sorted(possible), dtype=int)

    def _rankable_candidate_indices(self, source_idx: int) -> np.ndarray:
        """Keep direct matches in the same precise or known coarse food family."""
        source = self.df.iloc[source_idx]
        if NON_FOOD_PRODUCT.search(source["product_name"]):
            return np.array([], dtype=int)
        candidates = self._compatible_candidate_indices(source_idx)
        if len(candidates) == 0:
            return candidates
        categories = self.df["main_category"].values[candidates]
        same_category = categories == source["main_category"]
        coarse = COARSE_CATEGORY.get(source["main_category"])
        if coarse is None:
            return candidates[same_category]
        same_coarse = np.array([COARSE_CATEGORY.get(category) == coarse for category in categories])
        return candidates[same_category | same_coarse]

    def _shared_specific_tags(self, source_idx: int, target_idx: int, limit: int = 3) -> list[str]:
        """The product-type tags that made this pair eligible, rarest (most specific) first."""
        shared = (self._category_tag_sets[source_idx] & self._category_tag_sets[target_idx]
                  - NON_SUBSTITUTE_ANCESTORS)
        return sorted(shared, key=lambda tag: (len(self._specific_tag_to_indices.get(tag, ())), tag))[:limit]

    def _similarities(self, source_idx: int, candidates: np.ndarray) -> np.ndarray:
        """Score compatible candidates using the cached sparse global matrix."""
        return cosine_similarity(self.matrix[source_idx], self.matrix[candidates]).ravel()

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

    @staticmethod
    def _is_direct_category_match(source: pd.Series, target: pd.Series) -> bool:
        """Reject related-but-not-substitutable items using OFF taxonomy tags."""
        source_tags = set(str(source["categories_tags"]).split())
        target_tags = set(str(target["categories_tags"]).split())
        return BasketShift._taxonomy_tags_match(
            source_tags, target_tags,
            source["main_category"] == target["main_category"],
        )

    @staticmethod
    def _taxonomy_tags_match(
        source_tags: set[str] | frozenset[str],
        target_tags: set[str] | frozenset[str],
        same_main_category: bool,
    ) -> bool:
        for sweet, salty in CONTRASTING_ROLES:
            if sweet in source_tags and salty in target_tags:
                return False
            if salty in source_tags and sweet in target_tags:
                return False

        shared_specific_tags = source_tags & target_tags - NON_SUBSTITUTE_ANCESTORS
        return bool(shared_specific_tags)

    def search(self, q: str, limit: int = 15, source_only: bool = False) -> list[dict]:
        q = _fold(q.strip())
        if not q:
            return []
        hay = self._search_text.iloc[:self.local_catalog_count] if source_only else self._search_text
        idxs = np.where(hay.str.contains(q, regex=False))[0][:limit]
        return [self._row_dict(i) for i in idxs]

    @staticmethod
    def _copy_swap(swap: dict | None) -> dict | None:
        if swap is None:
            return None
        return {**swap, "from": dict(swap["from"]), "to": dict(swap["to"])}

    def best_swap(self, code: str) -> dict | None:
        key = str(code)
        if key not in self._best_swap_cache:
            self._best_swap_cache[key] = self._compute_best_swap(key)
        return self._copy_swap(self._best_swap_cache[key])

    def _compute_best_swap(self, code: str) -> dict | None:
        idx = self.code_to_idx.get(str(code))
        if idx is None:
            return None
        src = self.df.iloc[idx]
        if src["effective_grade"] not in SWAPPABLE or NON_FOOD_PRODUCT.search(src["product_name"]):
            return None
        # Only swap to products with a REAL a/b grade (no chaining predictions).
        # Candidate lookup is global when the official worldwide export has been
        # loaded; an inverted taxonomy index avoids scoring unrelated products.
        cand = self._rankable_candidate_indices(idx)
        if len(cand) == 0:
            return None

        cand_cat = self.df["main_category"].values[cand]
        src_cat = src["main_category"]
        src_coarse = COARSE_CATEGORY.get(src_cat)

        # Candidate tiers remain useful for ranking, but every cross-category
        # suggestion must share a product-type taxonomy tag. There is deliberately
        # no unrestricted global fallback: a related product is not necessarily a substitute.
        same_cat_mask = (cand_cat == src_cat)
        tiers = [("same_category", same_cat_mask)]
        if src_coarse is not None:
            coarse_vec = np.array([COARSE_CATEGORY.get(c) for c in cand_cat])
            tiers.append(("same_coarse", coarse_vec == src_coarse))

        sims = self._similarities(idx, cand)
        for tier, mask in tiers:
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
                    "co2_saved": round(before - target["co2e_kg"], 2),
                    "why": {"shared_tags": self._shared_specific_tags(idx, int(cand[best])),
                            "tier": tier}}
        # No compatible match above threshold - stay honest, no swap.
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
