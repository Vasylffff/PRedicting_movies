import numpy as np
import pandas as pd
from pathlib import Path
import argparse

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_squared_log_error
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, BaggingRegressor


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # drop unnamed columns
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False, regex=True)]
    return df


def build_features(df: pd.DataFrame, target_col: str, use_log_target: bool) -> tuple[pd.DataFrame, pd.Series]:
    # keep numeric columns only for now
    num_df = df.select_dtypes(include=[np.number]).copy()

    # drop target leakage columns
    leakage = {
        "WorldwideBoxOffice_adjusted_2024",
        "WorldwideBoxOffice",
        "revenue_num",
    }

    # drop ratings if present
    ratings = {"tmdb_rating"}

    # Always drop IDs
    ids = {
        "ID",
        "id",
        "tmdb_id",
        "collection_id",
        "__prod_num",
        "__tmdb_num",
        "__prod_num_clean",
        "__tmdb_num_clean",
    }

    drop_cols = (leakage - {target_col}) | ids | ratings
    drop_cols = [c for c in drop_cols if c in num_df.columns]

    y_raw = num_df[target_col]
    X = num_df.drop(columns=drop_cols + [target_col], errors="ignore")

    # drop rows with missing target
    mask = y_raw.notna() & (y_raw >= 0)
    X = X.loc[mask]
    y = y_raw.loc[mask]

    if use_log_target:
        # log1p target for stability
        y = np.log1p(y)

    return X, y


def calculate_metrics(y_true, y_pred, use_log_target: bool):
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    msle = mean_squared_log_error(np.maximum(y_true, 0), np.maximum(y_pred, 0))

    if use_log_target:
        # MAPE on original scale
        y_true_orig = np.expm1(y_true)
        y_pred_orig = np.expm1(y_pred)
        mape = np.mean(np.abs((y_true_orig - y_pred_orig) / np.maximum(y_true_orig, 1e-9))) * 100
    else:
        mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-9))) * 100

    return r2, mse, msle, mape


def run_for_target(df: pd.DataFrame, target_col: str, random_state: int = 42, use_log_target: bool = True):
    X, y = build_features(df, target_col, use_log_target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=10, min_samples_split=10, min_samples_leaf=5, random_state=random_state
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=random_state),
        "BaggingTree": BaggingRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=10, min_samples_split=10, min_samples_leaf=5, random_state=random_state
            ),
            n_estimators=50,
            random_state=random_state,
        ),
    }

    results = []

    for name, model in models.items():
        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", model),
            ]
        )

        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)

        train_metrics = calculate_metrics(y_train, train_pred, use_log_target)
        test_metrics = calculate_metrics(y_test, test_pred, use_log_target)

        results.append(
            {
                "target": target_col,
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

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Run baseline regressions (compare models).")
    parser.add_argument("--no-log-target", action="store_true", help="Disable log1p transform of target.")
    parser.add_argument("--run-both", action="store_true", help="Run both log and no-log versions and save separate files.")
    parser.add_argument("--input", help="Input CSV path")
    parser.add_argument("--target", help="Target column (optional)")
    args = parser.parse_args()

    data_path = Path(args.input) if args.input else Path(__file__).with_name(
        "final_version_table_with_top50_production_companies_genres_countries_cleaned_p0.05.csv"
    )
    if not data_path.exists():
        raise SystemExit(f"Missing file: {data_path}")

    df = load_data(data_path)

    if args.target:
        targets = [args.target] if args.target in df.columns else []
    else:
        targets = [
            col for col in ["WorldwideBoxOffice_adjusted_2024", "WorldwideBoxOffice"] if col in df.columns
        ]

    if not targets:
        raise SystemExit("No target columns found.")

    def _run_and_save(use_log_target: bool, out_path: Path):
        all_results = []
        for target in targets:
            res = run_for_target(df, target, use_log_target=use_log_target)
            all_results.append(res)
        results = pd.concat(all_results, ignore_index=True)
        results.to_csv(out_path, index=False)
        print(f"Saved results: {out_path}")
        print(results.sort_values(["target", "test_r2"], ascending=[True, False]).to_string(index=False))

    if args.run_both:
        _run_and_save(True, Path(__file__).with_name("regression_results_log.csv"))
        _run_and_save(False, Path(__file__).with_name("regression_results_no_log.csv"))
    else:
        out = Path(__file__).with_name("regression_results.csv")
        _run_and_save(not args.no_log_target, out)


if __name__ == "__main__":
    main()
