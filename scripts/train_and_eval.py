"""Train per-category majority baseline + TF-IDF/RandomForest Eco-Score model.

Reports one stratified 80/20 holdout plus repeated 5-fold cross-validation, so the
headline number is not the luck of a single 208-product split.

Usage:  python scripts/train_and_eval.py
Output: models/ecoscore_model.joblib, reports/benchmark_results.json, reports/confusion_matrix.png
"""
from __future__ import annotations

import copy
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import sklearn  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split  # noqa: E402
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


def build_pipeline(clf=None) -> Pipeline:
    pre = ColumnTransformer([
        ("text", TfidfVectorizer(max_features=500, ngram_range=(1, 2)), "text"),
        ("pack", TfidfVectorizer(max_features=100), "packaging_tags"),
        ("num", StandardScaler(), NUMERIC),
    ])
    if clf is None:
        clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                     class_weight="balanced", n_jobs=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


def progress(done: int, total: int, started: float, label: str) -> None:
    """One-line progress bar with a time estimate, so a retrain is never mistaken for a hang."""
    elapsed = time.time() - started
    left = f"about {elapsed / done * (total - done):.0f}s left" if 0 < done < total else ("done" if done else "starting")
    bar = "#" * round(24 * done / total)
    end = "\r" if sys.stdout.isatty() and done < total else "\n"
    print(f"  [{bar:<24}] {done:>2}/{total} {label:<22} {left:<16}", end=end, flush=True)


def cross_validate(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, n_repeats: int = 3,
                   on_fold=None) -> dict:
    """Score baseline, RandomForest and a linear alternative on identical folds.

    Every model is refit from scratch inside each fold, so TF-IDF vocabularies and
    scaling never see the fold's test products.
    """
    candidates = {
        "baseline": ("Per-category majority grade", CategoryMajorityBaseline()),
        "random_forest": ("TF-IDF + StandardScaler + RandomForest(200)", build_pipeline()),
        "logistic_regression": ("TF-IDF + StandardScaler + LogisticRegression", build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"))),
    }
    scores = {key: [] for key in candidates}
    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    for train, test in folds.split(X, y):
        for key, (_name, estimator) in candidates.items():
            pred = copy.deepcopy(estimator).fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
            scores[key].append((accuracy_score(y.iloc[test], pred),
                                f1_score(y.iloc[test], pred, average="macro", labels=GRADES, zero_division=0)))
        if on_fold:
            on_fold()
    arrays = {key: np.array(values) for key, values in scores.items()}
    lift = arrays["random_forest"][:, 0] - arrays["baseline"][:, 0]
    return {
        "n_splits": n_splits, "n_repeats": n_repeats, "n_folds": int(len(lift)),
        "models": {key: {"name": candidates[key][0],
                         "accuracy_mean": round(float(a[:, 0].mean()), 4),
                         "accuracy_std": round(float(a[:, 0].std()), 4),
                         "macro_f1_mean": round(float(a[:, 1].mean()), 4),
                         "macro_f1_std": round(float(a[:, 1].std()), 4)}
                   for key, a in arrays.items()},
        "rf_vs_baseline": {"accuracy_lift_mean": round(float(lift.mean()), 4),
                           "accuracy_lift_min": round(float(lift.min()), 4),
                           "folds_rf_wins": int((lift > 0).sum())},
    }


def per_grade(y_true, y_pred) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=GRADES, zero_division=0)
    return {g: {"precision": round(float(p), 3), "recall": round(float(r), 3),
                "f1": round(float(f), 3), "support": int(n)}
            for g, p, r, f, n in zip(GRADES, precision, recall, f1, support)}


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

    # 17 steps: the holdout fit, 15 cross-validation splits and the final refit.
    started, total, done = time.time(), 17, 0
    progress(done, total, started, "holdout split")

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
    done += 1
    progress(done, total, started, "cross-validation")

    def fold_done() -> None:
        nonlocal done
        done += 1
        progress(done, total, started, "cross-validation" if done < total - 1 else "final model")

    cv = cross_validate(X, y, on_fold=fold_done)
    results = {
        "dataset": {"total_products": int(len(df)),
                    "labelled_products": int(len(labelled)),
                    "missing_ecoscore_pct": round(float((df["ecoscore_grade"] == "missing").mean() * 100), 2),
                    "train_size": int(len(X_tr)), "test_size": int(len(X_te)),
                    "grade_distribution": y.value_counts().sort_index().to_dict()},
        **metrics,
        "cross_validation": cv,
        "per_grade": per_grade(y_te, ym),
        "environment": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__},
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
    progress(total, total, started, "model saved")

    print(f"Baseline  acc={metrics['baseline']['accuracy']:.3f}  macroF1={metrics['baseline']['macro_f1']:.3f}")
    print(f"AI model  acc={metrics['ai_model']['accuracy']:.3f}  macroF1={metrics['ai_model']['macro_f1']:.3f}")
    for key, m in cv["models"].items():
        print(f"CV {cv['n_splits']}x{cv['n_repeats']} {key:<20} acc={m['accuracy_mean']:.3f}±{m['accuracy_std']:.3f}  "
              f"macroF1={m['macro_f1_mean']:.3f}±{m['macro_f1_std']:.3f}")
    print(f"Saved model -> {MODEL_PATH.relative_to(ROOT)}; reports -> reports/")


if __name__ == "__main__":
    main()
