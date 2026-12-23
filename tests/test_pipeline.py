import math

import numpy as np
import pandas as pd
import pytest

from src.evaluate import CaloriePredictor, atwater
from src.preprocess import FEATURES, clean_numeric, preprocess
from src.train import save, train


@pytest.mark.parametrize("raw, expected", [
    ("72g", 72.0), ("6.2 g", 6.2), ("0.00 mg", 0.0), ("381", 381.0), (381, 381.0),
    ("1,200 mg", 1200.0), ("-0.5g", -0.5),
])
def test_clean_numeric_reads_units(raw, expected):
    assert clean_numeric(raw) == expected


@pytest.mark.parametrize("raw", [None, float("nan"), "N/A", "", "g"])
def test_clean_numeric_gives_nan_for_junk(raw):
    assert math.isnan(clean_numeric(raw))


def test_preprocess_drops_missing_target_and_fills_medians():
    raw = pd.DataFrame({
        "name": ["a", "b", "c"],
        "protein": ["10g", None, "30g"],
        "fat": ["1g", "2g", "3g"],
        "calories": ["100", None, "300"],
    })
    out = preprocess(raw)
    assert list(out["name"]) == ["a", "c"]
    assert out["protein"].tolist() == [10.0, 30.0]
    raw.loc[0, "protein"] = None
    assert preprocess(raw)["protein"].tolist() == [30.0, 30.0]


def test_preprocess_needs_name_and_calories():
    with pytest.raises(ValueError):
        preprocess(pd.DataFrame({"protein": [1]}))


def _synthetic(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.uniform(0, 30, n) for f in FEATURES})
    df["calories"] = 4 * df.protein + 9 * df.fat + 4 * df.carbohydrate + rng.normal(0, 2, n)
    df["name"] = [f"food {i}" for i in range(n)]
    return df


def test_train_save_and_predict_round_trip(tmp_path):
    results, fitted, scaler, features = train(_synthetic(), quick=True)
    assert set(results["Model"]) == {"Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}
    best = save(results, fitted, scaler, features, tmp_path / "models", tmp_path / "metrics")
    assert best == "Linear Regression"
    p = CaloriePredictor(tmp_path / "models")
    food = {"protein": 20, "fat": 10, "carbohydrate": 5}
    assert p.predict(food) == pytest.approx(atwater(food), abs=8)


def test_committed_model_beats_nothing_silly():
    """The shipped model must give sane numbers for real foods when inputs are scaled."""
    p = CaloriePredictor()
    assert 140 < p.predict({"protein": 31, "fat": 3.6, "sodium": 74}) < 180
    assert p.predict({}) >= 0
