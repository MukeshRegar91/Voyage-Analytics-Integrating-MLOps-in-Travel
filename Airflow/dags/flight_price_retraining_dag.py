"""
Flight Price Model - Automated Retraining DAG
------------------------------------------------
Orchestrates the flight price regression pipeline end-to-end, on a schedule:
    1. extract_data       -- confirm the training CSV is present and readable
    2. preprocess_data    -- feature engineering (one-hot encoding, scaling)
    3. train_and_log_model -- train Random Forest, log params/metrics to MLflow
    4. export_model       -- save the retrained model back to the shared
                              "saved model and requirements" folder used by
                              both the Flask API and the Streamlit app

This mirrors mlflow_tracking.py, but as a scheduled, orchestrated Airflow
pipeline instead of a single manually-run script -- each step is a separate,
independently retriable task, with the whole run's history visible in the
Airflow UI.
"""

from __future__ import annotations

import pickle
from datetime import datetime

import pandas as pd
from airflow.decorators import dag, task

# Paths INSIDE the Airflow container (mapped via docker-compose.yaml volumes to
# the real EDA / ML Model folders on the host machine)
DATA_PATH = "/opt/airflow/data/EDA/flights_eda_Modified_data.csv"
MODEL_OUTPUT_DIR = "/opt/airflow/data/saved_model"
MLFLOW_TRACKING_URI = "sqlite:////opt/airflow/data/saved_model/mlflow.db"
EXPERIMENT_NAME = "flight-price-prediction-airflow"


@dag(
    dag_id="flight_price_retraining_pipeline",
    description="Retrains the flight price regression model and logs it to MLflow",
    schedule="@weekly",  # runs automatically once a week; trigger manually anytime from the UI too
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["capstone", "regression", "flight-price"],
)
def flight_price_retraining_pipeline():

    @task
    def extract_data() -> str:
        """Confirms the training data is present and readable before anything else runs."""
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded {len(df)} rows from {DATA_PATH}")
        return DATA_PATH

    @task
    def preprocess_data(data_path: str) -> dict:
        """Same feature engineering as Flight_Price_ML_Model.ipynb: one-hot encode
        categoricals, drop redundant/identifier columns, split, and scale."""
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        df = pd.read_csv(data_path)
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

        # Persist intermediate artifacts to disk so the next task can pick them up
        # (Airflow tasks run in separate processes, so large DataFrames aren't
        # passed directly between tasks -- only small values/paths are)
        X_train_scaled.to_pickle("/tmp/X_train.pkl")
        X_test_scaled.to_pickle("/tmp/X_test.pkl")
        y_train.to_pickle("/tmp/y_train.pkl")
        y_test.to_pickle("/tmp/y_test.pkl")
        with open("/tmp/feature_columns.pkl", "wb") as f:
            pickle.dump(X_train_scaled.columns.tolist(), f)
        with open("/tmp/scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

        return {"rows_train": len(X_train_scaled), "rows_test": len(X_test_scaled)}

    @task
    def train_and_log_model(preprocess_info: dict) -> dict:
        """Trains the Random Forest (the model selected as best in the notebook)
        and logs the run to MLflow."""
        import mlflow
        import mlflow.sklearn
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        X_train = pd.read_pickle("/tmp/X_train.pkl")
        X_test = pd.read_pickle("/tmp/X_test.pkl")
        y_train = pd.read_pickle("/tmp/y_train.pkl")
        y_test = pd.read_pickle("/tmp/y_test.pkl")

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)

        rf_params = {"n_estimators": 150, "max_depth": None, "min_samples_leaf": 1, "random_state": 42, "n_jobs": -1}

        with mlflow.start_run(run_name="airflow_scheduled_retrain"):
            mlflow.log_params(rf_params)

            model = RandomForestRegressor(**rf_params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = mean_squared_error(y_test, y_pred) ** 0.5

            mlflow.log_metric("r2_score", r2)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.sklearn.log_model(model, name="model")

            print(f"Retrained model -> R2={r2:.6f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

        with open("/tmp/retrained_model.pkl", "wb") as f:
            pickle.dump(model, f)

        return {"r2_score": r2, "mae": mae, "rmse": rmse}

    @task
    def export_model(metrics: dict) -> str:
        """Copies the freshly retrained model (plus scaler/feature columns) into the
        shared folder the Flask API and Streamlit app already read from -- this is
        the step that actually puts the new model into production use."""
        import shutil

        # Simple quality gate: only replace the production model if it's at least
        # as good as a reasonable minimum bar. Prevents a bad retrain from
        # silently overwriting a working model.
        if metrics["r2_score"] < 0.90:
            raise ValueError(
                f"Retrained model R2 ({metrics['r2_score']:.4f}) is below the 0.90 "
                "quality gate -- refusing to overwrite the production model."
            )

        shutil.copyfile("/tmp/retrained_model.pkl", f"{MODEL_OUTPUT_DIR}/flight_price_model.pkl")
        shutil.copyfile("/tmp/scaler.pkl", f"{MODEL_OUTPUT_DIR}/flight_price_scaler.pkl")
        shutil.copyfile("/tmp/feature_columns.pkl", f"{MODEL_OUTPUT_DIR}/flight_price_feature_columns.pkl")

        print(f"Exported retrained model (R2={metrics['r2_score']:.6f}) to {MODEL_OUTPUT_DIR}")
        return "export_complete"

    # Task dependency chain
    data_path = extract_data()
    preprocess_info = preprocess_data(data_path)
    metrics = train_and_log_model(preprocess_info)
    export_model(metrics)


flight_price_retraining_pipeline()