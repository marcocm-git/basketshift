"""Tests for the explicitly simulated Spanish retailer prototype."""
from __future__ import annotations

from app.retailers import STORE_BY_ID, get_product_offers, list_stores, plan_basket


REQUESTED_STORES = {
    "mercadona", "caprabo", "lidl", "aldi", "dia", "suma", "soldi", "alcampo", "carrefour",
}


def test_store_directory_is_complete_and_marked_simulated():
    stores = list_stores()
    assert {store["id"] for store in stores} == REQUESTED_STORES
    assert all(store["is_simulated"] for store in stores)
    assert all("delivery_available" in store for store in stores)
    assert all("minimum_order_eur" in store for store in stores)


def test_product_offers_are_deterministic_and_cover_multiple_stores():
    product = {"code": "8410783320813", "main_category": "meats"}
    first = get_product_offers(product)
    second = get_product_offers(product)
    assert first == second
    assert len(first) >= 3
    assert all(offer["is_simulated"] for offer in first)
    assert all(offer["price_eur"] > 0 for offer in first)


def test_allocator_splits_products_to_minimize_item_prices():
    products = [
        {"code": "a", "product_name": "A", "main_category": "meats"},
        {"code": "b", "product_name": "B", "main_category": "dairies"},
    ]
    offers = {
        "a": [
            {"store_id": "mercadona", "price_eur": 2.00},
            {"store_id": "dia", "price_eur": 9.00},
        ],
        "b": [
            {"store_id": "mercadona", "price_eur": 10.00},
            {"store_id": "dia", "price_eur": 3.00},
        ],
    }
    plan = plan_basket(products, lambda product: offers[product["code"]])
    assignments = {item["code"]: store["id"] for store in plan["stores"] for item in store["items"]}
    assert assignments == {"a": "mercadona", "b": "dia"}
    assert plan["item_subtotal_eur"] == 5.00
    assert plan["store_count"] == 2
    assert plan["estimated_total_eur"] >= plan["item_subtotal_eur"]
    assert plan["is_simulated"] is True


def test_delivery_fee_applies_only_when_minimum_is_met():
    product = {"code": "c", "product_name": "Large basket", "main_category": "meats"}
    plan = plan_basket(
        [product],
        lambda _product: [{"store_id": "mercadona", "price_eur": 60.00}],
    )
    assert plan["stores"][0]["delivery_eligible"] is True
    assert plan["stores"][0]["delivery_fee_eur"] == STORE_BY_ID["mercadona"]["delivery_fee_eur"]

    small_plan = plan_basket(
        [product],
        lambda _product: [{"store_id": "mercadona", "price_eur": 12.00}],
    )
    assert small_plan["stores"][0]["delivery_eligible"] is False
    assert small_plan["stores"][0]["delivery_fee_eur"] == 0
    assert small_plan["stores"][0]["delivery_minimum_shortfall_eur"] == 38.0
