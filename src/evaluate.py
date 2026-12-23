"""Notebook 04 as a script: score the saved model on the held-out split and try a few foods.

Unlike the notebook's live test, inputs are scaled before predicting: the saved Linear
Regression was trained on StandardScaler output, so raw grams give wrong numbers.

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .preprocess import TARGET

ROOT = Path(__file__).resolve().parent.parent

EXAMPLES = {
    "Grilled chicken breast": {"protein": 31, "fat": 3.6, "carbohydrate": 0, "fiber": 0, "sugars": 0,
                               "sodium": 74, "saturated_fatty_acids": 1,
                               "monounsaturated_fatty_acids": 1.2, "polyunsaturated_fatty_acids": 0.8},
    "Almonds": {"protein": 21, "fat": 50, "carbohydrate": 22, "fiber": 12.5, "sugars": 4.4,
                "sodium": 1, "saturated_fatty_acids": 3.8, "monounsaturated_fatty_acids": 31,
                "polyunsaturated_fatty_acids": 12},
    "White rice, cooked": {"protein": 2.7, "fat": 0.3, "carbohydrate": 28, "fiber": 0.4, "sugars": 0,
                           "sodium": 1, "saturated_fatty_acids": 0.1,
                           "monounsaturated_fatty_acids": 0.1, "polyunsaturated_fatty_acids": 0.1},
}


class CaloriePredictor:
    """Load the saved scaler + model and predict kcal per 100 g from nutrition values."""

    def __init__(self, models_dir: Path = ROOT / "models"):
        self.model = joblib.load(models_dir / "best_model.pkl")
        self.scaler = joblib.load(models_dir / "scaler.pkl")
        self.info = json.loads((models_dir / "model_info.json").read_text())
        self.features = self.info["features"]

    def predict_frame(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reindex(columns=self.features, fill_value=0).astype(float)
        return np.clip(self.model.predict(self.scaler.transform(X)), 0, None)

    def predict(self, values: dict) -> float:
        return float(self.predict_frame(pd.DataFrame([values]))[0])


def atwater(values: dict) -> float:
    """The textbook 4/9/4 estimate, for comparison."""
    return 4 * values.get("protein", 0) + 9 * values.get("fat", 0) + 4 * values.get("carbohydrate", 0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate the saved calorie model")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "nutrition_clean.csv")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = ap.parse_args(argv)

    p = CaloriePredictor(args.models_dir)
    df = pd.read_csv(args.data)
    _, X_te, _, y_te = train_test_split(df[p.features], df[TARGET], test_size=0.2, random_state=42)
    pred = p.predict_frame(X_te)
    base = X_te.apply(lambda r: atwater(r.to_dict()), axis=1)
    print(f"model    : {p.info['best_model']}")
    print(f"R2       : {r2_score(y_te, pred):.4f}   MAE: {mean_absolute_error(y_te, pred):.2f} kcal")
    print(f"Atwater  : R2 {r2_score(y_te, base):.4f}   MAE: {mean_absolute_error(y_te, base):.2f} kcal")
    for name, values in EXAMPLES.items():
        print(f"{name:24} model {p.predict(values):6.1f} kcal | 4/9/4 rule {atwater(values):6.1f} kcal")


if __name__ == "__main__":
    main()
