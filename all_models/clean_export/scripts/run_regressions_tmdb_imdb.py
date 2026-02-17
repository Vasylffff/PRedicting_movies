"""
Run regression comparisons on tmdb_imdb_features_onehot.csv.
Outputs:
- tmdb_imdb_regression_results.csv
- tmdb_imdb_regression_summary.csv (top 5 by test R2)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_squared_log_error

INPUT_FILE = Path(__file__).with_name("tmdb_imdb_features_onehot.csv")
OUT_RESULTS = Path(__file__).with_name("tmdb_imdb_regression_results.csv")
OUT_SUMMARY = Path(__file__).with_name("tmdb_imdb_regression_summary.csv")


def calculate_metrics(y_true_log, y_pred_log):
    r2 = r2_score(y_true_log, y_pred_log)
    mse = mean_squared_error(y_true_log, y_pred_log)
    msle = mean_squared_log_error(y_true_log, y_pred_log)

    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-9))) * 100

    return r2, mse, msle, mape


def main() -> None:
    if not INPUT_FILE.exists():
        raise SystemExit(f"Missing input file: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    if "revenue" not in df.columns:
        raise SystemExit("No 'revenue' column found.")

    # Drop ID/title/date text columns if present
    drop_cols = [c for c in ["id", "tconst", "title", "release_date"] if c in df.columns]

    y = pd.to_numeric(df["revenue"], errors="coerce")
    X = df.drop(columns=drop_cols + ["revenue"], errors="ignore")

    # Keep numeric features only
    X = X.select_dtypes(include=[np.number])

    # Filter valid target
    mask = y.notna() & (y > 0)
    X = X.loc[mask]
    y = np.log1p(y.loc[mask])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_specs = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=42),
        "Lasso": Lasso(random_state=42, max_iter=5000),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "BaggingTree": BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=42),
            random_state=42,
        ),
        "RandomForest": RandomForestRegressor(random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }

    results = []

    for name, model in model_specs.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ])

        pipe.fit(X_train, y_train)

        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)

        train_metrics = calculate_metrics(y_train, train_pred)
        test_metrics = calculate_metrics(y_test, test_pred)

        results.append(
            {
                "model": name,
                "train_r2": train_metrics[0],
                "train_mse": train_metrics[1],
                "train_msle": train_metrics[2],
                "train_mape": train_metrics[3],
                "test_r2": test_metrics[0],
                "test_mse": test_metrics[1],
                "test_msle": test_metrics[2],
                "test_mape": test_metrics[3],
                "n_features": X.shape[1],
                "n_rows": len(X),
            }
        )

    results_df = pd.DataFrame(results).sort_values("test_r2", ascending=False)
    results_df.to_csv(OUT_RESULTS, index=False)

    summary_df = results_df.head(5)
    summary_df.to_csv(OUT_SUMMARY, index=False)

    print(f"Saved: {OUT_RESULTS}")
    print(f"Saved: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
