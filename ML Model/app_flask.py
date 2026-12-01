"""
Flight Price Prediction - Flask REST API
------------------------------------------
Serves the tuned Random Forest regression model (from Flight_Price_ML_Model.ipynb)
for real-time flight price predictions.

Folder layout expected (relative to this file):
    ML Model/
      app_flask.py                          <- this file
      saved model and requirements/
        flight_price_model.pkl
        flight_price_scaler.pkl
        flight_price_feature_columns.pkl

Run locally with:
    python app_flask.py

Then test with:
    curl -X POST http://127.0.0.1:5000/predict ^
         -H "Content-Type: application/json" ^
         -d "{\"flightType\": \"firstClass\", \"agency\": \"FlyingDrops\", \"from_city\": \"Recife (PE)\", \"to_city\": \"Florianopolis (SC)\", \"distance\": 676.53, \"month\": 9}"
"""

import os
import pickle

import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model artifacts once, at startup (not on every request)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved model and requirements")

with open(os.path.join(MODEL_DIR, "flight_price_model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(MODEL_DIR, "flight_price_scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

with open(os.path.join(MODEL_DIR, "flight_price_feature_columns.pkl"), "rb") as f:
    feature_columns = pickle.load(f)

# The known categories the model was trained on -- used to validate incoming requests
KNOWN_CITIES = sorted({
    col.replace("from_", "") for col in feature_columns if col.startswith("from_")
} | {"Aracaju (SE)"})  # Aracaju was the dropped "baseline" city (drop_first=True)
KNOWN_FLIGHT_TYPES = ["economic", "premium", "firstClass"]
KNOWN_AGENCIES = ["CloudFy", "FlyingDrops", "Rainbow"]


# ---------------------------------------------------------------------------
# Helper: turn one raw request into the exact feature row the model expects
# ---------------------------------------------------------------------------
def build_feature_row(payload):
    """Builds a single-row DataFrame matching the training feature schema exactly:
    same one-hot columns, in the same order, scaled the same way."""
    row = {
        "distance": payload["distance"],
        "month": payload["month"],
    }

    # One-hot encode flightType (economic is the dropped baseline -> all-zero row)
    for ft in ["firstClass", "premium"]:
        row[f"flightType_{ft}"] = 1 if payload["flightType"] == ft else 0

    # One-hot encode agency (CloudFy is the dropped baseline -> all-zero row)
    for ag in ["FlyingDrops", "Rainbow"]:
        row[f"agency_{ag}"] = 1 if payload["agency"] == ag else 0

    # One-hot encode from/to city (Aracaju (SE) is the dropped baseline -> all-zero row)
    for col in feature_columns:
        if col.startswith("from_"):
            city = col.replace("from_", "")
            row[col] = 1 if payload["from_city"] == city else 0
        elif col.startswith("to_"):
            city = col.replace("to_", "")
            row[col] = 1 if payload["to_city"] == city else 0

    # Build the DataFrame in the exact column order the model was trained on
    df_row = pd.DataFrame([row])[feature_columns]

    # Scale the numeric columns using the SAME scaler fit during training
    df_row[["distance", "month"]] = scaler.transform(df_row[["distance", "month"]])

    return df_row


def validate_payload(payload):
    """Returns an error message string if the payload is invalid, else None."""
    required = ["flightType", "agency", "from_city", "to_city", "distance", "month"]
    missing = [f for f in required if f not in payload]
    if missing:
        return f"Missing required field(s): {', '.join(missing)}"

    if payload["flightType"] not in KNOWN_FLIGHT_TYPES:
        return f"'flightType' must be one of {KNOWN_FLIGHT_TYPES}"
    if payload["agency"] not in KNOWN_AGENCIES:
        return f"'agency' must be one of {KNOWN_AGENCIES}"
    if payload["from_city"] not in KNOWN_CITIES:
        return f"'from_city' must be one of {KNOWN_CITIES}"
    if payload["to_city"] not in KNOWN_CITIES:
        return f"'to_city' must be one of {KNOWN_CITIES}"
    try:
        float(payload["distance"])
        int(payload["month"])
    except (ValueError, TypeError):
        return "'distance' must be a number and 'month' must be an integer (1-12)"
    if not (1 <= int(payload["month"]) <= 12):
        return "'month' must be between 1 and 12"

    return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    """Simple health check -- useful for Docker/Kubernetes readiness probes later."""
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    error = validate_payload(payload)
    if error:
        return jsonify({"error": error}), 400

    try:
        feature_row = build_feature_row(payload)
        predicted_price = float(model.predict(feature_row)[0])
    except Exception as exc:  # noqa: BLE001 -- surface a clean error to the API caller
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    return jsonify({
        "predicted_price": round(predicted_price, 2),
        "input": payload,
    })


if __name__ == "__main__":
    # debug=False is important here: Flask's debug/auto-reloader mode is meant only
    # for local development and can behave unpredictably (as seen earlier) -- it
    # should always be off before this runs inside a Docker container or in production.
    app.run(host="0.0.0.0", port=5000, debug=False)