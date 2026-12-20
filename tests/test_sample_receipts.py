"""Tests for the randomized, category-diverse simulated receipt profiles."""
from __future__ import annotations

from app import main


def test_receipt_profiles_have_varied_categories_without_repeated_families():
    assert len(main.RECEIPT_PROFILES) == 4

    meat_categories = {"meats", "hams", "sausages", "poultry"}
    dairy_categories = {"dairies", "cheeses", "plant-based-milk-alternatives"}
    staple_categories = {"rices", "pastas", "breads", "breakfast-cereals"}
    snack_categories = {"snacks", "biscuits", "chocolates"}

    for _, categories in main.RECEIPT_PROFILES.values():
        assert len(categories) == 8
        assert len(set(categories)) == 8
        assert sum(category in meat_categories for category in categories) == 1
        assert sum(category in dairy_categories for category in categories) == 1
        assert sum(category in staple_categories for category in categories) == 1
        assert sum(category in snack_categories for category in categories) == 1


def test_sample_receipt_selects_a_different_profile_from_excluded_one(monkeypatch):
    monkeypatch.setattr(main.random, "choice", lambda choices: choices[-1])
    monkeypatch.setattr(
        main,
        "build_sample_receipt",
        lambda profile_id: [{"receipt_line": profile_id, "product": {"code": profile_id}}],
    )

    receipt = main.sample_receipt(exclude="mercado")

    assert receipt["receipt_id"] != "mercado"
    assert receipt["receipt_name"] == main.RECEIPT_PROFILES[receipt["receipt_id"]][0]
    assert receipt["codes"] == [receipt["receipt_id"]]
