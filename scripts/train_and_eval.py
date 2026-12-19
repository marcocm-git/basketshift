"""Train per-category majority baseline + TF-IDF/RandomForest Eco-Score model.

Usage:  python scripts/train_and_eval.py
Output: models/ecoscore_model.joblib, reports/benchmark_results.json, reports/confusion_matrix.png
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.features import NUMERIC, prepare_features  # noqa: E402

DATA = ROOT / "data" / "processed" / "off_spain_clean.csv"
MODEL_PATH = ROOT / "models" / "ecoscore_model.joblib"
REPORT_DIR = ROOT / "reports"
GRADES = list("abcde")


class CategoryMajorityBaseline:
    """Predict the most frequent grade of the product's main_category."""

    def fit(self, X: pd.DataFrame, y: pd.Series):
        df = pd.DataFrame({"cat": X["main_category"].values, "y": y.values})
        self.overall_ = y.mode().iloc[0]
        self.map_ = df.groupby("cat")["y"].agg(lambda s: s.mode().iloc[0]).to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([self.map_.get(c, self.overall_) for c in X["main_category"]])


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("text", TfidfVectorizer(max_features=500, ngram_range=(1, 2)), "text"),
        ("pack", TfidfVectorizer(max_features=100), "packaging_tags"),
        ("num", StandardScaler(), NUMERIC),
    ])
    clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                 class_weight="balanced", n_jobs=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


def examples(X_test, y_test, y_pred, correct: bool, n: int = 2) -> list[dict]:
    out = []
    for name, cat, t, p in zip(X_test["product_name"], X_test["main_category"], y_test, y_pred):
        if (t == p) == correct:
            out.append({"product_name": name, "main_category": cat,
                        "true_grade": t, "predicted_grade": p})
        if len(out) >= n:
            break
    return out


def plot_cm(cm: np.ndarray, path: Path) -> None:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#020617")
    ax.set_facecolor("#020617")
    sns.heatmap(cm, annot=True, fmt="d", cmap="crest", cbar=False, ax=ax,
                xticklabels=[g.upper() for g in GRADES], yticklabels=[g.upper() for g in GRADES],
                linewidths=0.5, linecolor="#0f172a")
    ax.set_xlabel("Predicted Eco-Score", color="#34d399")
    ax.set_ylabel("True Eco-Score", color="#34d399")
    ax.set_title("BasketShift RandomForest - Confusion Matrix", color="white")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    if not DATA.exists():
        sys.exit("Run scripts/fetch_data.py first.")
    df = pd.read_csv(DATA, dtype={"code": str}, keep_default_na=False)
    labelled = df[df["ecoscore_grade"].isin(GRADES)].reset_index(drop=True)
    X = prepare_features(labelled)
    y = labelled["ecoscore_grade"]
    print(f"Labelled products: {len(labelled)} / {len(df)}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    base = CategoryMajorityBaseline().fit(X_tr, y_tr)
    yb = base.predict(X_te)

    model = build_pipeline().fit(X_tr, y_tr)
    ym = model.predict(X_te)

    metrics = {
        "baseline": {"name": "Per-category majority grade",
                     "accuracy": round(accuracy_score(y_te, yb), 4),
                     "macro_f1": round(f1_score(y_te, yb, average="macro", labels=GRADES, zero_division=0), 4)},
        "ai_model": {"name": "TF-IDF + StandardScaler + RandomForest(200)",
                     "accuracy": round(accuracy_score(y_te, ym), 4),
                     "macro_f1": round(f1_score(y_te, ym, average="macro", labels=GRADES, zero_division=0), 4)},
    }
    results = {
        "dataset": {"total_products": int(len(df)),
                    "labelled_products": int(len(labelled)),
                    "missing_ecoscore_pct": round(float((df["ecoscore_grade"] == "missing").mean() * 100), 2),
                    "train_size": int(len(X_tr)), "test_size": int(len(X_te)),
                    "grade_distribution": y.value_counts().sort_index().to_dict()},
        **metrics,
        "successes": examples(X_te, y_te, ym, True),
        "failures": examples(X_te, y_te, ym, False),
    }

    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    (REPORT_DIR / "benchmark_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_cm(confusion_matrix(y_te, ym, labels=GRADES), REPORT_DIR / "confusion_matrix.png")

    # Refit on all labelled data for deployment.
    final = build_pipeline().fit(X, y)
    joblib.dump(final, MODEL_PATH)

    print(f"Baseline  acc={metrics['baseline']['accuracy']:.3f}  macroF1={metrics['baseline']['macro_f1']:.3f}")
    print(f"AI model  acc={metrics['ai_model']['accuracy']:.3f}  macroF1={metrics['ai_model']['macro_f1']:.3f}")
    print(f"Saved model -> {MODEL_PATH.relative_to(ROOT)}; reports -> reports/")


if __name__ == "__main__":
    main()
