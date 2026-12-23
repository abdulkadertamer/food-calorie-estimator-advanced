"""Notebook 03 as a script: train the candidate models, compare them, save the best one.

Writes models/best_model.pkl, models/scaler.pkl, models/model_info.json and
results/metrics/model_comparison.csv in the same format app.py reads.

Usage:
    python -m src.train                # full run (includes a small grid search)
    python -m src.train --quick        # skip the grid search
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .preprocess import FEATURES, TARGET

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

# Linear models see scaled inputs; tree models see raw values (as in the notebook).
SCALED = {"Linear Regression"}


def candidate_models(quick: bool) -> dict:
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_split=10, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1, random_state=SEED),
    }
    if not quick:
        models["Random Forest (Tuned)"] = GridSearchCV(
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [8, 12, None], "min_samples_split": [5, 10]},
            cv=3, scoring="r2", n_jobs=-1,
        )
    return models


def train(df: pd.DataFrame, quick: bool = False):
    features = [f for f in FEATURES if f in df.columns]
    X, y = df[features], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    rows, fitted = [], {}
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, model in candidate_models(quick).items():
        tr, te = (X_tr_s, X_te_s) if name in SCALED else (X_tr, X_te)
        model.fit(tr, y_tr)
        if isinstance(model, GridSearchCV):
            model = model.best_estimator_
        pred = model.predict(te)
        cv = cross_val_score(model, tr, y_tr, cv=kf, scoring="r2")
        rows.append({
            "Model": name,
            "MAE": round(mean_absolute_error(y_te, pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_te, pred))), 2),
            "R2": round(r2_score(y_te, pred), 4),
            "CV Mean": round(cv.mean(), 4),
            "CV Std": round(cv.std(), 4),
        })
        fitted[name] = model
    results = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    return results, fitted, scaler, features


def save(results, fitted, scaler, features, models_dir: Path, metrics_dir: Path) -> str:
    best = results.iloc[0]
    if best["Model"] not in SCALED:
        # app.py always scales before predicting, so only a scaled model can be served as is.
        print(f"note: {best['Model']} won but app.py expects a scaled model; serving the best scaled one")
        best = results[results["Model"].isin(SCALED)].iloc[0]
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best["Model"]], models_dir / "best_model.pkl")
    joblib.dump(scaler, models_dir / "scaler.pkl")
    info = {"best_model": best["Model"], "features": features, "r2_score": float(best["R2"]),
            "mae": float(best["MAE"]), "cv_mean": float(best["CV Mean"])}
    (models_dir / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")
    results.to_csv(metrics_dir / "model_comparison.csv", index=False)
    return best["Model"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train and compare calorie models")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "nutrition_clean.csv")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--metrics-dir", type=Path, default=ROOT / "results" / "metrics")
    ap.add_argument("--quick", action="store_true", help="skip the grid search")
    args = ap.parse_args(argv)
    results, fitted, scaler, features = train(pd.read_csv(args.data), quick=args.quick)
    print(results.to_string(index=False))
    print("saved:", save(results, fitted, scaler, features, args.models_dir, args.metrics_dir))


if __name__ == "__main__":
    main()
