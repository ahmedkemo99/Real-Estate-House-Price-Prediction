"""House price prediction: Linear Regression vs gradient boosting.

The original notebook's house_data.csv was never committed to this repo, so
this script generates a documented, reproducible synthetic dataset with the
same columns (Area, Bedrooms, LocationScore, Price) and a non-linear price
formula, then compares models honestly on a held-out test set.
All metrics below are measured on that synthetic data only.

Run: python train.py   (writes data/house_data.csv and results/metrics.json)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).parent
FEATURES = ["Area", "Bedrooms", "LocationScore"]
SEED = 42


def make_dataset(n: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Synthetic houses: price depends non-linearly on area/location."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(50, 350, n).round(1)
    bedrooms = rng.integers(1, 7, n)
    location = rng.uniform(1, 10, n).round(2)
    price = (
        400 * area
        + 18000 * bedrooms
        + 9000 * location**1.6
        + 55 * area * location          # interaction: area worth more in good areas
        + 25000 * np.log1p(area)
        + rng.normal(0, 18000, n)
    ).round(0)
    return pd.DataFrame({"Area": area, "Bedrooms": bedrooms,
                         "LocationScore": location, "Price": price})


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["AreaPerBedroom"] = out["Area"] / out["Bedrooms"]
    out["AreaXLocation"] = out["Area"] * out["LocationScore"]
    out["LogArea"] = np.log1p(out["Area"])
    return out


def metrics(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def build_models() -> dict:
    models = {
        "LinearRegression (before)": Pipeline(
            [("scaler", MinMaxScaler()), ("model", LinearRegression())]),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, random_state=SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            random_state=SEED),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9, random_state=SEED)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=31,
            random_state=SEED, verbose=-1)
    except ImportError:
        pass
    try:
        from catboost import CatBoostRegressor
        models["CatBoost"] = CatBoostRegressor(
            iterations=500, learning_rate=0.05, depth=6,
            random_seed=SEED, verbose=False)
    except ImportError:
        pass
    return models


def main():
    df = make_dataset()
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "house_data.csv", index=False)

    data = add_features(df)
    feature_cols = FEATURES + ["AreaPerBedroom", "AreaXLocation", "LogArea"]
    X, y = data[feature_cols], data["Price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED)

    results = {}
    fitted = {}
    for name, model in build_models().items():
        # 5-fold CV on the training part + final held-out test metrics.
        cv_pred = cross_val_predict(model, X_train, y_train,
                                    cv=KFold(5, shuffle=True, random_state=SEED))
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = {
            "cv": metrics(y_train, cv_pred),
            "test": metrics(y_test, model.predict(X_test)),
        }
        print(f"{name:28s} test MAE={results[name]['test']['mae']:>10.0f} "
              f"RMSE={results[name]['test']['rmse']:>10.0f} "
              f"R2={results[name]['test']['r2']:.4f}")

    best_name = min(results, key=lambda n: results[n]["test"]["mae"])
    best = fitted[best_name]
    print(f"\nBest by test MAE: {best_name}")

    # --- SHAP explanations for the best tree model (if available) ---
    shap_summary = None
    try:
        import shap
        explainer = shap.TreeExplainer(best)
        shap_values = explainer.shap_values(X_test)
        importance = np.abs(shap_values).mean(axis=0)
        shap_summary = {col: round(float(v), 2)
                        for col, v in sorted(zip(feature_cols, importance),
                                             key=lambda p: -p[1])}
        print("Mean |SHAP| by feature:", shap_summary)
    except Exception as exc:
        print(f"SHAP skipped: {exc}")

    # --- Prediction interval: split-conformal on the best model ---
    interval = None
    try:
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_train, y_train, test_size=0.25, random_state=SEED)
        from copy import deepcopy
        cal_model = deepcopy(best).fit(X_fit, y_fit)
        residuals = np.abs(y_cal.values - cal_model.predict(X_cal))
        # Conformal quantile for 80% coverage (finite-sample correction)
        level = min(1.0, np.ceil((len(residuals) + 1) * 0.80) / len(residuals))
        q = float(np.quantile(residuals, level))
        test_pred = best.predict(X_test)
        coverage = float(np.mean(np.abs(y_test.values - test_pred) <= q))
        interval = {"method": "split-conformal", "nominal": "80%",
                    "test_coverage": round(coverage, 4),
                    "half_width": round(q, 2), "mean_width": round(2 * q, 2)}
        print(f"Conformal 80% interval: test coverage {coverage:.3f}, "
              f"+/- {q:,.0f}")
    except Exception as exc:
        print(f"Prediction interval skipped: {exc}")

    # Example prediction with explanation-ready output
    example = add_features(pd.DataFrame(
        [{"Area": 180, "Bedrooms": 4, "LocationScore": 8.0}]))[feature_cols]
    example_pred = float(best.predict(example)[0])
    print(f"Example 180m2 / 4 bed / location 8 -> {example_pred:,.0f}")

    out = {
        "dataset": {"rows": int(len(df)), "synthetic": True, "seed": SEED,
                    "note": "Original house_data.csv was not in the repo; "
                            "reproducible synthetic data, same columns."},
        "features": feature_cols,
        "models": results,
        "best_by_test_mae": best_name,
        "shap_mean_abs": shap_summary,
        "prediction_interval": interval,
        "example_prediction": round(example_pred, 2),
    }
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    print("wrote results/metrics.json")


if __name__ == "__main__":
    main()
