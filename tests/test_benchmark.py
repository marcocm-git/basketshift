"""Cross-validated benchmark: the model must beat the baseline on every fold."""
import pandas as pd

from app.features import prepare_features
from scripts.train_and_eval import DATA, GRADES, cross_validate


def test_random_forest_beats_baseline_across_folds():
    df = pd.read_csv(DATA, dtype={"code": str}, keep_default_na=False)
    labelled = df[df["ecoscore_grade"].isin(GRADES)].reset_index(drop=True)
    cv = cross_validate(prepare_features(labelled), labelled["ecoscore_grade"], n_repeats=1)

    assert cv["n_folds"] == 5
    assert set(cv["models"]) == {"baseline", "random_forest", "logistic_regression"}
    assert cv["rf_vs_baseline"]["folds_rf_wins"] == cv["n_folds"]
    assert cv["models"]["random_forest"]["macro_f1_mean"] > cv["models"]["baseline"]["macro_f1_mean"]
