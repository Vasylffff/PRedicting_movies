from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_squared_log_error

BASE = Path(__file__).resolve().parent
INPUT_FILE = BASE / "tmdb_imdb_features_onehot.csv"
OUT_RESULTS = BASE / "tmdb_imdb_regression_results_raw_pval.csv"
OUT_SUMMARY = BASE / "tmdb_imdb_regression_summary_raw_pval.csv"

TARGET_COL = "revenue"
EXCLUDE_SUBSTRINGS = ["revenue", "profit", "roi"]
DROP_COLS = ["id", "tconst", "title", "release_date"]
PVAL_THRESHOLD = 0.05
FALLBACK_TOP_K = 20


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
    if TARGET_COL not in df.columns:
        raise SystemExit(f"No '{TARGET_COL}' column found.")

    y = pd.to_numeric(df[TARGET_COL], errors="coerce")
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns] + [TARGET_COL], errors="ignore")

    # Remove leakage by substring
    cols_to_drop = [c for c in X.columns if any(sub in c for sub in EXCLUDE_SUBSTRINGS)]
    X = X.drop(columns=cols_to_drop, errors="ignore")

    # Keep numeric features only
    X = X.select_dtypes(include=[np.number])

    # Filter valid target
    mask = y.notna() & (y > 0)
    X = X.loc[mask]
    y = np.log1p(y.loc[mask])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # OLS p-value filter
    X_train_const = sm.add_constant(X_train, has_constant="add")
    ols = sm.OLS(y_train, X_train_const)
    ols_res = ols.fit()
    pvals = ols_res.pvalues.drop(labels=[c for c in ["const"] if c in ols_res.pvalues.index], errors="ignore")

    selected = pvals[pvals < PVAL_THRESHOLD].index.tolist()
    if not selected:
        # fallback to top-K smallest p-values
        selected = pvals.sort_values().head(FALLBACK_TOP_K).index.tolist()

    X_train_sel = X_train[selected]
    X_test_sel = X_test[selected]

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

        pipe.fit(X_train_sel, y_train)

        train_pred = pipe.predict(X_train_sel)
        test_pred = pipe.predict(X_test_sel)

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
                "n_features": X_train_sel.shape[1],
                "n_rows": len(X),
                "pval_threshold": PVAL_THRESHOLD,
            }
        )

    results_df = pd.DataFrame(results).sort_values("test_r2", ascending=False)
    results_df.to_csv(OUT_RESULTS, index=False)
    results_df.head(5).to_csv(OUT_SUMMARY, index=False)

    print(f"Selected features (p<{PVAL_THRESHOLD}): {len(selected)}")
    print(f"Saved: {OUT_RESULTS}")
    print(f"Saved: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
