"""
Flight Price Prediction - MLflow Experiment Tracking
-------------------------------------------------------
Retrains the same 3 models from Flight_Price_ML_Model.ipynb (Linear Regression,
Random Forest, HistGradientBoosting), but logs each one as an MLflow run --
parameters, metrics, and the model artifact itself -- so every training attempt
is versioned and comparable, and the best model is registered for deployment.

Folder layout expected (relative to this file):
    ML Model/
      mlflow_tracking.py                 <- this file
      flights_eda_Modified_data.csv
      mlruns/                            <- created automatically by MLflow

Run with:
    python mlflow_tracking.py

Then view the MLflow dashboard with (note: different port than Flask's 5000):
    mlflow ui --port 5001
and open http://127.0.0.1:5001 in your browser.
"""

import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# The CSV lives in a sibling "EDA" folder (e.g. ".../model building/EDA/..."),
# not inside this "ML Model" folder -- go up one level, then into EDA.
DATA_PATH = os.path.join(BASE_DIR, "..", "EDA", "flights_eda_Modified_data.csv")

EXPERIMENT_NAME = "flight-price-prediction"
REGISTERED_MODEL_NAME = "flight-price-predictor"


def load_and_prepare_data():
    """Same preprocessing as Flight_Price_ML_Model.ipynb: one-hot encode categoricals,
    drop redundant/identifier columns, split, and scale numeric features."""
    df = pd.read_csv(DATA_PATH)
    df_model = pd.get_dummies(df, columns=["flightType", "agency", "from", "to"], drop_first=True)

    drop_cols = ["travelCode", "userCode", "date", "route", "day_of_week", "time", "price"]
    X = df_model.drop(columns=drop_cols)
    y = df_model["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    num_cols = ["distance", "month"]
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

    return X_train_scaled, X_test_scaled, y_train, y_test


def log_model_run(run_name, model, params, X_train, X_test, y_train, y_test):
    """Trains one model inside its own MLflow run and logs params/metrics/artifact."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5

        mlflow.log_metric("r2_score", r2)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)

        mlflow.sklearn.log_model(model, name="model")

        print(f"[{run_name}] R2={r2:.6f}  MAE={mae:.4f}  RMSE={rmse:.4f}")
        return mlflow.active_run().info.run_id, r2


def main():
    # Anchor MLflow's tracking store to THIS script's folder, not whatever folder
    # the terminal happens to be in when it's launched -- avoids permission errors
    # if the script is run while the terminal is sitting in an unrelated/protected folder.
    # A SQLite database is used (not the plain folder-based store) since recent MLflow
    # versions require a database backend.
    db_path = os.path.join(BASE_DIR, "mlflow.db").replace("\\", "/")
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_and_prepare_data()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}\n")

    results = []

    # --- Model 1: Linear Regression (baseline) ---
    run_id, r2 = log_model_run(
        "linear_regression_baseline",
        LinearRegression(),
        {"model_type": "LinearRegression"},
        X_train, X_test, y_train, y_test,
    )
    results.append(("linear_regression_baseline", run_id, r2))

    # --- Model 2: Random Forest (tuned params from the notebook's RandomizedSearchCV) ---
    rf_params = {"n_estimators": 150, "max_depth": None, "min_samples_leaf": 1, "random_state": 42, "n_jobs": -1}
    run_id, r2 = log_model_run(
        "random_forest_tuned",
        RandomForestRegressor(**rf_params),
        {**rf_params, "model_type": "RandomForestRegressor"},
        X_train, X_test, y_train, y_test,
    )
    results.append(("random_forest_tuned", run_id, r2))

    # --- Model 3: HistGradientBoosting (tuned params from the notebook's RandomizedSearchCV) ---
    hgb_params = {"max_iter": 250, "max_depth": 10, "learning_rate": 0.1, "random_state": 42}
    run_id, r2 = log_model_run(
        "hist_gradient_boosting_tuned",
        HistGradientBoostingRegressor(**hgb_params),
        {**hgb_params, "model_type": "HistGradientBoostingRegressor"},
        X_train, X_test, y_train, y_test,
    )
    results.append(("hist_gradient_boosting_tuned", run_id, r2))

    # --- Register the best model (highest R2) in the MLflow Model Registry ---
    best_name, best_run_id, best_r2 = max(results, key=lambda r: r[2])
    print(f"\nBest model: {best_name} (R2={best_r2:.6f}) -- registering as '{REGISTERED_MODEL_NAME}'")

    model_uri = f"runs:/{best_run_id}/model"
    mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

    print(f"\nDone. Run 'mlflow ui --port 5001' and open http://127.0.0.1:5001 to view all runs.")


if __name__ == "__main__":
    main()