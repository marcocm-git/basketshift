"""End-to-end smoke test: data -> model -> predict missing -> semantic swap -> CO2 savings.

Usage: python smoke_test.py   (exit code 0 on PASS)
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles (cp1252)

checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main() -> int:
    try:
        check("dataset exists", (ROOT / "data/processed/off_spain_clean.csv").exists())
        check("model exists", (ROOT / "models/ecoscore_model.joblib").exists())
        check("benchmark exists", (ROOT / "reports/benchmark_results.json").exists())

        from app.recommender import BasketShift
        bs = BasketShift()
        check("recommender loaded", True, f"({len(bs.df)} products)")

        missing = bs.df[bs.df["ecoscore_grade"] == "missing"]
        if len(missing):
            p = bs.product(missing.iloc[0]["code"])
            check("predict missing Eco-Score", p["predicted"] and p["effective_grade"] in "abcde",
                  f"-> '{p['product_name']}' = {p['effective_grade'].upper()} ({p['confidence']:.0%})")
        else:
            check("predict missing Eco-Score", True, "(no missing products in dataset; skipped)")

        swap = None
        for code in bs.df[bs.df["effective_grade"].isin(["d", "e"])]["code"]:
            swap = bs.best_swap(code)
            if swap:
                break
        check("semantic swap found", swap is not None,
              f"-> '{swap['from']['product_name']}' => '{swap['to']['product_name']}' "
              f"(sim {swap['similarity']:.2f}, saves {swap['co2_saved']} kg)" if swap else "")

        basket = bs.df[bs.df["effective_grade"].isin(["c", "d", "e"])]["code"].head(8).tolist()
        res = bs.analyze_basket(basket)
        check("pareto basket analysis", res["total_co2e_kg"] > 0 and res["after_co2e_kg"] <= res["total_co2e_kg"],
              f"-> {res['total_co2e_kg']} kg -> {res['after_co2e_kg']} kg (-{res['reduction_pct']}%)")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        check("no exceptions", False)

    failed = [c for c in checks if not c[1]]
    print("\n" + ("SMOKE TEST: PASS" if not failed else f"SMOKE TEST: FAIL ({len(failed)} failed)"))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
