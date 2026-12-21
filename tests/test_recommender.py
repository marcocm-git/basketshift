"""Behavioural tests for the BasketShift recommender and Pareto optimizer.

These run against the real cleaned CSV, the real RandomForest model, and the
real TF-IDF swap index, so they exercise the actual code paths rather than
mocks or hard-coded values. Each test encodes an invariant that would FAIL if
the corresponding logic were reverted:

    * swap targets must carry a REAL (never AI-predicted) a/b grade;
    * the tiered candidate selection prefers same-category, then compatible
        taxonomy matches, without an unrestricted global fallback;
  * CO2 savings come from the Eco-Score tier proxy, not a free number;
  * analyze_basket's Pareto aggregation stays internally consistent.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.recommender import (
    CO2_PROXY,
    COARSE_CATEGORY,
    GOOD_GRADES,
    SIM_THRESHOLD,
    SWAPPABLE,
)

MEAT_DAIRY_GROUPS = {"meats", "hams", "sausages", "cheeses", "dairies"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _swappable_codes(bs, limit=None, categories=None):
    df = bs.df
    mask = df["effective_grade"].isin(SWAPPABLE)
    if categories is not None:
        mask &= df["main_category"].isin(categories)
    codes = df[mask]["code"].tolist()
    return codes[:limit] if limit else codes


def _same_category_has_real_match(bs, code) -> bool:
    """True iff a REAL a/b product in the SAME main_category clears SIM_THRESHOLD.

    Recomputed independently of best_swap so the tiering test does not just
    mirror the implementation it is checking.
    """
    idx = bs.code_to_idx[code]
    src = bs.df.iloc[idx]
    cand = bs._compatible_candidate_indices(idx)
    same = bs.df["main_category"].values[cand] == src["main_category"]
    same_cand = cand[same]
    if len(same_cand) == 0:
        return False
    sims = bs._similarities(idx, same_cand)
    return bool((sims >= SIM_THRESHOLD).any())


# --------------------------------------------------------------------------
# dataset / fixture sanity
# --------------------------------------------------------------------------
def test_engine_loads_expected_dataset(bs):
    assert len(bs.df) > 1000
    assert set(bs.df["effective_grade"].unique()) <= set("abcde")
    # every effective grade must have a CO2 proxy value
    assert set(bs.df["effective_grade"].unique()) <= set(CO2_PROXY)
    if bs.world_candidate_count == 0:
        pytest.skip("optional worldwide catalog not downloaded; run scripts/fetch_world_candidates.py")
    assert bs.world_candidate_count >= 100_000


# --------------------------------------------------------------------------
# Model 1: missing Eco-Score prediction
# --------------------------------------------------------------------------
def test_missing_ecoscore_gets_predicted(bs):
    missing = bs.df[bs.df["ecoscore_grade"] == "missing"]
    assert len(missing) > 0, "fixture expects products with missing Eco-Score"

    # sample a few to make sure prediction is consistent, not a one-off fluke
    for code in missing["code"].head(10):
        p = bs.product(code)
        assert p["predicted"] is True
        assert p["ecoscore_grade"] == "missing"
        assert p["effective_grade"] in set("abcde")
        assert 0.0 < p["confidence"] <= 1.0
        # co2e proxy must follow the predicted effective grade
        assert p["co2e_kg"] == CO2_PROXY[p["effective_grade"]]


def test_real_grade_products_are_not_predicted(bs):
    real = bs.df[bs.df["ecoscore_grade"].isin(list("abcde"))].head(10)
    for code in real["code"]:
        p = bs.product(code)
        assert p["predicted"] is False
        assert p["confidence"] == 1.0
        assert p["effective_grade"] == p["ecoscore_grade"]


# --------------------------------------------------------------------------
# Model 2: semantic swap
# --------------------------------------------------------------------------
def test_best_swap_none_for_good_grade_product(bs):
    good = bs.df[bs.df["effective_grade"].isin(list(GOOD_GRADES))]
    assert len(good) > 0
    for code in good["code"].head(15):
        assert bs.best_swap(code) is None, "a/b products are not swappable"


def test_best_swap_unknown_code_returns_none(bs):
    assert bs.best_swap("does-not-exist-0000") is None


def test_best_swap_target_is_real_ab_grade_and_saves_co2(bs):
    """Core honesty invariant: a swap target always has a REAL a/b grade
    (never an AI-predicted one), clears the similarity threshold, and its
    co2_saved equals the tier-proxy delta. Fails if we ever chain predictions."""
    checked = 0
    for code in _swappable_codes(bs, limit=120):
        swap = bs.best_swap(code)
        if swap is None:
            continue
        checked += 1
        to = swap["to"]
        src = bs.product(code)

        # REAL a/b grade, not a prediction
        assert to["ecoscore_grade"] in GOOD_GRADES
        assert to["predicted"] is False

        # similarity is the raw cosine and clears the threshold
        assert swap["similarity"] >= SIM_THRESHOLD

        # co2_saved is derived from the proxy, and the swap helps
        expected = round(CO2_PROXY[src["effective_grade"]] - CO2_PROXY[to["effective_grade"]], 2)
        assert swap["co2_saved"] == expected
        assert swap["co2_saved"] > 0

    assert checked > 40, "expected many sampled swappable products to yield a swap"


# --------------------------------------------------------------------------
# Tiered same-category / taxonomy-match preference
# --------------------------------------------------------------------------
def test_swap_prefers_same_category_when_available(bs):
    """If a real a/b target exists in the SAME main_category above threshold,
    the chosen swap must be same-category. This would FAIL under the old
    global-only ranking, which could prefer a merely related category."""
    forced = 0
    violations = []
    for code in _swappable_codes(bs, limit=180):
        swap = bs.best_swap(code)
        if swap is None:
            continue
        if not _same_category_has_real_match(bs, code):
            continue
        forced += 1
        if swap["to"]["main_category"] != swap["from"]["main_category"]:
            violations.append(
                (swap["from"]["main_category"], swap["to"]["main_category"],
                 swap["from"]["product_name"], swap["to"]["product_name"])
            )
    assert forced > 50, "expected many sampled products with a same-category target"
    assert violations == [], f"tiering broken, same-category target ignored: {violations[:5]}"


def test_direct_candidate_above_threshold_is_never_skipped(bs):
    """A taxonomy-compatible real a/b candidate above threshold must remain eligible."""
    checked = 0
    missed = []
    for code in _swappable_codes(bs, limit=180):
        idx = bs.code_to_idx[code]
        cand = bs._rankable_candidate_indices(idx)
        if len(cand) == 0:
            continue
        sims = bs._similarities(idx, cand)
        if not bool((sims >= SIM_THRESHOLD).any()):
            continue  # genuinely unmatched products correctly return no swap
        checked += 1
        swap = bs.best_swap(code)
        if swap is None:
            missed.append(bs.product(code)["product_name"])
            continue
        # the returned similarity is the RAW cosine and clears the threshold
        assert swap["similarity"] >= SIM_THRESHOLD
        assert swap["to"]["predicted"] is False
        assert swap["to"]["ecoscore_grade"] in GOOD_GRADES
    assert checked > 50, "expected many sampled products with an above-threshold target"
    assert missed == [], (
        "best_swap returned None despite an above-threshold direct real a/b target "
        f"({len(missed)} products, e.g. {missed[:5]})"
    )


def test_taxonomy_blocks_ham_to_pate_and_sweet_to_savoury(bs):
    """Actual demo false positives must be blocked even inside the same main category."""
    df = bs.df
    ham = df[df["code"] == "8410783320813"].iloc[0]
    pate = df[df["product_name"].str.lower().str.contains("pat", regex=False)
              & df["categories_tags"].str.contains(r"\bpate\b", regex=True)].iloc[0]
    assert not bs._is_direct_category_match(ham, pate)
    ham_swap = bs.best_swap(ham["code"])
    assert ham_swap is None or "pate" not in ham_swap["to"]["product_name"].lower()

    sweet = df[df["code"] == "7622210204424"].iloc[0]
    salty = df[df["code"] == "8434165466333"].iloc[0]
    assert not bs._is_direct_category_match(sweet, salty)

    sweet_sample = df[df["categories_tags"].str.contains(r"\bsweet-snacks\b", regex=True)
               & df["effective_grade"].isin(SWAPPABLE)].iloc[0]
    savoury_sample = df[df["categories_tags"].str.contains(r"\bsalty-snacks\b", regex=True)
                 & ~df["categories_tags"].str.contains(r"\bsweet-snacks\b", regex=True)].iloc[0]
    assert not bs._is_direct_category_match(sweet_sample, savoury_sample)

    sweet_swap = bs.best_swap(sweet["code"])
    assert sweet_swap is None or not (
        "salty-snacks" in bs.df.iloc[bs.code_to_idx[sweet_swap["to"]["code"]]]["categories_tags"]
        or "cracker" in sweet_swap["to"]["product_name"].lower()
    )


def test_meat_dairy_swaps_stay_in_coarse_group(bs):
    """Representative meat/dairy items must swap within their same or coarse
    food group (never to a dessert / bread / snack) whenever a swap is found.
    Asserted in aggregate over the whole group, not against one product name."""
    found = 0
    same_or_coarse = 0
    for code in _swappable_codes(bs, limit=150, categories=MEAT_DAIRY_GROUPS):
        swap = bs.best_swap(code)
        if swap is None:
            continue
        found += 1
        sc = swap["from"]["main_category"]
        tc = swap["to"]["main_category"]
        same = tc == sc
        coarse = (
            COARSE_CATEGORY.get(sc) is not None
            and COARSE_CATEGORY.get(tc) == COARSE_CATEGORY.get(sc)
        )
        if same or coarse:
            same_or_coarse += 1

    assert found > 40, "expected many sampled meat/dairy swaps in the dataset"
    # Overwhelmingly same-or-coarse; a tiny tail of odd OFF categorisations is
    # tolerated, but a reverted tiering would scatter these far more widely.
    assert same_or_coarse / found >= 0.9


# --------------------------------------------------------------------------
# Pareto basket optimizer
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def basket_codes(bs):
    # a mixed basket of swappable (c/d/e) items so there is work to do
    return _swappable_codes(bs, limit=8)


def test_analyze_basket_invariants(bs, basket_codes):
    res = bs.analyze_basket(basket_codes, top_k=3)

    assert res["total_co2e_kg"] > 0
    assert res["after_co2e_kg"] <= res["total_co2e_kg"]

    pareto = res["pareto_swaps"]
    assert len(pareto) <= 3

    # co2_saved_kg is exactly the sum of the Pareto swaps' savings
    assert res["co2_saved_kg"] == round(sum(s["co2_saved"] for s in pareto), 2)

    # after = total - saved
    assert res["after_co2e_kg"] == round(res["total_co2e_kg"] - res["co2_saved_kg"], 2)

    # reduction_pct is consistent with saved/total
    expected_pct = round(100 * res["co2_saved_kg"] / res["total_co2e_kg"], 1)
    assert res["reduction_pct"] == expected_pct

    # every Pareto swap carries its share of the basket footprint
    for s in pareto:
        assert "pct_of_basket" in s
        assert s["pct_of_basket"] == round(100 * s["co2_saved"] / res["total_co2e_kg"], 1)

    # Pareto swaps are sorted by savings descending (most impact first)
    saved_vals = [s["co2_saved"] for s in pareto]
    assert saved_vals == sorted(saved_vals, reverse=True)


def test_analyze_basket_empty_is_safe(bs):
    res = bs.analyze_basket([])
    assert res["total_co2e_kg"] == 0
    assert res["pareto_swaps"] == []
    assert res["reduction_pct"] == 0


def test_search_ignores_accents_and_case(bs):
    """A shopper typing 'jamon' must get the same products as 'jamón' or 'JAMÓN'."""
    plain = [p["code"] for p in bs.search("jamon", limit=2000, source_only=True)]
    accented = [p["code"] for p in bs.search("jamón", limit=2000, source_only=True)]
    upper = [p["code"] for p in bs.search("JAMÓN", limit=2000, source_only=True)]
    assert plain and plain == accented == upper
    assert any("jamón" in bs.product(code)["product_name"].lower() for code in plain)
