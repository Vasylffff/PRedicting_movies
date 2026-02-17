import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_squared_log_error


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False, regex=True)]
    return df


def build_features(df: pd.DataFrame, target_col: str):
    num_df = df.select_dtypes(include=[np.number]).copy()

    leakage = {"WorldwideBoxOffice_adjusted_2024", "WorldwideBoxOffice", "revenue_num"}
    ids = {"ID", "id", "tmdb_id", "collection_id", "__prod_num", "__tmdb_num", "__prod_num_clean", "__tmdb_num_clean"}
    ratings = {"tmdb_rating"}

    drop_cols = (leakage - {target_col}) | ids | ratings
    drop_cols = [c for c in drop_cols if c in num_df.columns]

    y = num_df[target_col]
    X = num_df.drop(columns=drop_cols + [target_col], errors="ignore")

    mask = y.notna() & (y >= 0)
    X = X.loc[mask]
    y = np.log1p(y.loc[mask])

    return X, y


def calculate_metrics(y_true_log, y_pred_log):
    r2 = r2_score(y_true_log, y_pred_log)
    mse = mean_squared_error(y_true_log, y_pred_log)
    msle = mean_squared_log_error(y_true_log, y_pred_log)

    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-9))) * 100

    return r2, mse, msle, mape


def run_search(name, pipe, param_dist, X_train, y_train):
    if not param_dist:
        # no tuning, just fit
        pipe.fit(X_train, y_train)
        return pipe, None

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=25,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def main():
    data_path = Path(__file__).with_name("final_version_table_with_top50_production_companies_genres_countries_cleaned_p0.05.csv")
    if not data_path.exists():
        raise SystemExit(f"Missing file: {data_path}")

    df = load_data(data_path)
    targets = [c for c in ["WorldwideBoxOffice_adjusted_2024", "WorldwideBoxOffice"] if c in df.columns]
    if not targets:
        raise SystemExit("No target columns found.")

    results = []

    for target_col in targets:
        X, y = build_features(df, target_col)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model_specs = {
            "GradientBoosting": (
                GradientBoostingRegressor(random_state=42),
                {
                    "model__n_estimators": [200, 400, 600],
                    "model__learning_rate": [0.03, 0.05, 0.1],
                    "model__max_depth": [2, 3, 4],
                    "model__subsample": [0.7, 0.85, 1.0],
                    "model__min_samples_split": [2, 5, 10],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            "RandomForest": (
                RandomForestRegressor(random_state=42, n_jobs=-1),
                {
                    "model__n_estimators": [200, 400, 600],
                    "model__max_depth": [10, 15, 20, None],
                    "model__min_samples_split": [2, 5, 10],
                    "model__min_samples_leaf": [1, 2, 4],
                    "model__max_features": ["sqrt", "log2", 0.5],
                },
            ),
            "DecisionTree": (
                DecisionTreeRegressor(random_state=42),
                {
                    "model__max_depth": [6, 10, 15, None],
                    "model__min_samples_split": [2, 5, 10],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            "BaggingTree": (
                BaggingRegressor(
                    estimator=DecisionTreeRegressor(random_state=42),
                    random_state=42,
                ),
                {
                    "model__n_estimators": [50, 100, 200],
                    "model__estimator__max_depth": [6, 10, 15, None],
                    "model__estimator__min_samples_split": [2, 5, 10],
                    "model__estimator__min_samples_leaf": [1, 2, 4],
                },
            ),
            "LinearRegression": (
                LinearRegression(),
                {},
            ),
            "Ridge": (
                Ridge(random_state=42),
                {"model__alpha": [0.1, 1.0, 10.0, 50.0]},
            ),
            "Lasso": (
                Lasso(random_state=42, max_iter=5000),
                {"model__alpha": [0.001, 0.01, 0.1, 1.0]},
            ),
        }

        # Optional XGBoost if installed
        try:
            import xgboost as xgb

            model_specs["XGBoost"] = (
                xgb.XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=-1,
                ),
                {
                    "model__n_estimators": [200, 400, 600],
                    "model__max_depth": [3, 5, 7],
                    "model__learning_rate": [0.03, 0.05, 0.1],
                    "model__subsample": [0.7, 0.85, 1.0],
                    "model__colsample_bytree": [0.7, 0.85, 1.0],
                },
            )
        except Exception:
            pass

        for name, (model, param_dist) in model_specs.items():
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", model),
            ])

            best_model, best_params = run_search(
                name, pipe, param_dist, X_train, y_train
            )

            train_pred = best_model.predict(X_train)
            test_pred = best_model.predict(X_test)

            train_metrics = calculate_metrics(y_train, train_pred)
            test_metrics = calculate_metrics(y_test, test_pred)

            results.append(
                {
                    "target": target_col,
                    "model": name,
                    "best_params": best_params,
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

    out = Path(__file__).with_name("all_models_tuning_results.csv")
    df_out = pd.DataFrame(results)
    try:
        df_out.to_csv(out, index=False)
        print(f"Saved: {out}")
    except PermissionError:
        fallback = out.with_name("all_models_tuning_results_updated.csv")
        try:
            df_out.to_csv(fallback, index=False)
            print(f"Saved (fallback): {fallback}")
        except PermissionError:
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            fallback_ts = out.with_name(f"all_models_tuning_results_{timestamp}.csv")
            df_out.to_csv(fallback_ts, index=False)
            print(f"Saved (timestamp fallback): {fallback_ts}")


if __name__ == "__main__":
    main()
