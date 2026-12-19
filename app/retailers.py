"""Clearly simulated Spanish supermarket offers and basket-allocation helpers.

Open Food Facts records products, not retailer listings. Every price, availability
flag, delivery fee/window, and minimum-order value in this module is demo data.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
from math import fsum
from typing import Callable


STORES: list[dict] = [
    {"id": "mercadona", "name": "Mercadona", "delivery_available": True,
     "delivery_fee_eur": 5.95, "minimum_order_eur": 50.0, "delivery_window": "Next-day slots (demo)"},
    {"id": "caprabo", "name": "Caprabo", "delivery_available": True,
     "delivery_fee_eur": 4.95, "minimum_order_eur": 30.0, "delivery_window": "Same/next-day slots (demo)"},
    {"id": "lidl", "name": "Lidl", "delivery_available": False,
     "delivery_fee_eur": 0.0, "minimum_order_eur": 0.0, "delivery_window": "Pickup only (demo)"},
    {"id": "aldi", "name": "Aldi", "delivery_available": False,
     "delivery_fee_eur": 0.0, "minimum_order_eur": 0.0, "delivery_window": "Pickup only (demo)"},
    {"id": "dia", "name": "DIA", "delivery_available": True,
     "delivery_fee_eur": 3.95, "minimum_order_eur": 25.0, "delivery_window": "Same/next-day slots (demo)"},
    {"id": "suma", "name": "Suma", "delivery_available": True,
     "delivery_fee_eur": 4.50, "minimum_order_eur": 25.0, "delivery_window": "Local delivery window (demo)"},
    {"id": "soldi", "name": "Soldi", "delivery_available": False,
     "delivery_fee_eur": 0.0, "minimum_order_eur": 0.0, "delivery_window": "Pickup only (demo)"},
    {"id": "alcampo", "name": "Alcampo", "delivery_available": True,
     "delivery_fee_eur": 4.50, "minimum_order_eur": 40.0, "delivery_window": "Same/next-day slots (demo)"},
    {"id": "carrefour", "name": "Carrefour", "delivery_available": True,
     "delivery_fee_eur": 4.99, "minimum_order_eur": 40.0, "delivery_window": "Same/next-day slots (demo)"},
]
STORE_BY_ID = {store["id"]: store for store in STORES}
MAX_STORES_PER_PLAN = 3

_CATEGORY_PRICE_ADD = {
    "meats": 2.00, "hams": 2.00, "sausages": 1.50, "poultry": 1.75,
    "fishes": 2.25, "cheeses": 1.50, "dairies": 0.75, "yogurts": 0.60,
}


def list_stores() -> list[dict]:
    """Return retailer metadata with an explicit demo-data marker."""
    return [{**store, "is_simulated": True} for store in STORES]


def _digest(code: str, store_id: str, purpose: str) -> bytes:
    return sha256(f"basketshift-demo:{code}:{store_id}:{purpose}".encode("utf-8")).digest()


def get_product_offers(product: dict) -> list[dict]:
    """Create stable, fake offers for a product; never implies live store stock."""
    code = str(product["code"])
    category = str(product.get("main_category", "")).lower()
    availability_scores = {store["id"]: _digest(code, store["id"], "stock")[0] for store in STORES}
    available_ids = {store_id for store_id, score in availability_scores.items() if score >= 52}
    # Ensure every sample product has a few illustrative retailer choices.
    if len(available_ids) < 3:
        available_ids.update(sorted(availability_scores, key=availability_scores.get, reverse=True)[:3])

    base_cents = 125 + int.from_bytes(_digest(code, "base", "price")[:2], "big") % 850
    base_cents += int(_CATEGORY_PRICE_ADD.get(category, 0) * 100)
    offers = []
    for store in STORES:
        if store["id"] not in available_ids:
            continue
        variation_cents = int.from_bytes(_digest(code, store["id"], "price")[:2], "big") % 181 - 90
        price_cents = max(49, base_cents + variation_cents)
        offers.append({
            "store_id": store["id"],
            "store_name": store["name"],
            "price_eur": round(price_cents / 100, 2),
            "is_simulated": True,
        })
    return offers


def plan_basket(
    products: list[dict],
    offer_provider: Callable[[dict], list[dict]] = get_product_offers,
) -> dict:
    """Minimize simulated item spend plus eligible delivery fees using at most 3 stores."""
    if not products:
        return {
            "items": [], "stores": [], "item_subtotal_eur": 0.0,
            "delivery_fees_eur": 0.0, "estimated_total_eur": 0.0,
            "is_simulated": True,
        }

    offers_by_code = {str(product["code"]): offer_provider(product) for product in products}
    best_plan: dict | None = None
    store_ids = [store["id"] for store in STORES]

    for count in range(1, min(MAX_STORES_PER_PLAN, len(store_ids)) + 1):
        for subset in combinations(store_ids, count):
            assigned: dict[str, list[dict]] = {store_id: [] for store_id in subset}
            valid = True
            for product in products:
                options = [
                    offer for offer in offers_by_code[str(product["code"])]
                    if offer["store_id"] in subset
                ]
                if not options:
                    valid = False
                    break
                offer = min(options, key=lambda item: (item["price_eur"], item["store_id"]))
                assigned[offer["store_id"]].append({
                    "code": str(product["code"]),
                    "product_name": product["product_name"],
                    "price_eur": round(float(offer["price_eur"]), 2),
                })
            if not valid:
                continue

            used_ids = [store_id for store_id in subset if assigned[store_id]]
            store_plans = []
            total_subtotal = 0.0
            total_delivery = 0.0
            for store_id in used_ids:
                store = STORE_BY_ID[store_id]
                items = assigned[store_id]
                subtotal = round(fsum(item["price_eur"] for item in items), 2)
                delivery_eligible = store["delivery_available"] and subtotal >= store["minimum_order_eur"]
                fee = store["delivery_fee_eur"] if delivery_eligible else 0.0
                shortfall = max(0.0, round(store["minimum_order_eur"] - subtotal, 2)) if store["delivery_available"] else 0.0
                total_subtotal += subtotal
                total_delivery += fee
                store_plans.append({
                    **store,
                    "is_simulated": True,
                    "items": items,
                    "subtotal_eur": subtotal,
                    "delivery_eligible": delivery_eligible,
                    "delivery_fee_eur": round(fee, 2),
                    "delivery_minimum_shortfall_eur": shortfall,
                    "delivery_status": (
                        "Eligible for demo delivery" if delivery_eligible
                        else f"Below demo minimum by €{shortfall:.2f}" if store["delivery_available"]
                        else "Pickup only in this demo"
                    ),
                })

            total_subtotal = round(total_subtotal, 2)
            total_delivery = round(total_delivery, 2)
            total = round(total_subtotal + total_delivery, 2)
            candidate = {
                "items": [item for store in store_plans for item in store["items"]],
                "stores": store_plans,
                "item_subtotal_eur": total_subtotal,
                "delivery_fees_eur": total_delivery,
                "estimated_total_eur": total,
                "store_count": len(store_plans),
                "max_stores_per_plan": MAX_STORES_PER_PLAN,
                "optimization_method": "Lowest simulated item prices plus eligible delivery fees; at most three stores, with ties favoring fewer stores.",
                "is_simulated": True,
            }
            rank = (total, len(store_plans), tuple(used_ids))
            if best_plan is None or rank < best_plan["_rank"]:
                candidate["_rank"] = rank
                best_plan = candidate

    if best_plan is None:
        raise ValueError("No simulated store offers were available for the full basket")
    best_plan.pop("_rank", None)
    return best_plan
