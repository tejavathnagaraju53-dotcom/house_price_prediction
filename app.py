import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "best_house_price_model.joblib")
METRICS_PATH = os.path.join("models", "model_metrics.json")

DEFAULT_LOCATIONS = [
    "London",
    "Manchester",
    "Birmingham",
    "Leeds",
    "Bristol",
    "Edinburgh",
]
DEFAULT_PROPERTY_TYPES = [
    "Detached",
    "Semi-Detached",
    "Terraced",
    "Flat",
]


def load_artifacts():
    model = None
    metadata = {
        "best_model": "Not Trained Yet",
        "best_metrics": {"mae": 0.0, "rmse": 0.0, "r2": 0.0},
        "all_models": {},
        "dataset_rows": 0,
        "valid_locations": DEFAULT_LOCATIONS,
        "valid_property_types": DEFAULT_PROPERTY_TYPES,
    }

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return model, metadata


def validate_payload(data: dict, metadata: dict):
    errors = {}

    location = str(data.get("location", "")).strip()
    property_type = str(data.get("property_type", "")).strip()

    valid_locations = metadata.get("valid_locations", DEFAULT_LOCATIONS)
    valid_types = metadata.get("valid_property_types", DEFAULT_PROPERTY_TYPES)

    if not location:
        errors["location"] = "Please select a property location."
    elif location not in valid_locations:
        errors["location"] = f"Location must be one of: {', '.join(valid_locations)}."

    if not property_type:
        errors["property_type"] = "Please select a property type."
    elif property_type not in valid_types:
        errors["property_type"] = f"Property type must be one of: {', '.join(valid_types)}."

    numeric_rules = {
        "bedrooms": {"min": 1, "max": 15, "label": "Bedrooms"},
        "bathrooms": {"min": 1, "max": 10, "label": "Bathrooms"},
        "floor_area": {"min": 20, "max": 1500, "label": "Floor area (sq m)"},
        "property_age": {"min": 0, "max": 300, "label": "Property age (years)"},
    }

    parsed_numeric = {}
    for field, rule in numeric_rules.items():
        raw_val = data.get(field)
        if raw_val is None or str(raw_val).strip() == "":
            errors[field] = f"{rule['label']} is required."
            continue
        try:
            val = float(raw_val)
            if val < rule["min"] or val > rule["max"]:
                errors[field] = (
                    f"{rule['label']} must be between {rule['min']} and {rule['max']}."
                )
            else:
                parsed_numeric[field] = val
        except (ValueError, TypeError):
            errors[field] = f"{rule['label']} must be a valid number."

    if errors:
        return None, errors

    cleaned_record = {
        "location": location,
        "property_type": property_type,
        "bedrooms": parsed_numeric["bedrooms"],
        "bathrooms": parsed_numeric["bathrooms"],
        "floor_area": parsed_numeric["floor_area"],
        "property_age": parsed_numeric["property_age"],
    }
    return cleaned_record, None


@app.route("/", methods=["GET"])
def index():
    _, metadata = load_artifacts()
    return render_template("index.html", metadata=metadata)


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    _, metadata = load_artifacts()
    return jsonify(metadata)


@app.route("/api/predict", methods=["POST"])
def predict():
    model, metadata = load_artifacts()
    if model is None:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Trained model not found. Run 'python train_model.py' first.",
                }
            ),
            503,
        )

    payload = request.get_json(silent=True) or {}
    cleaned_data, errors = validate_payload(payload, metadata)

    if errors:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Please correct the highlighted validation errors.",
                    "errors": errors,
                }
            ),
            400,
        )

    input_df = pd.DataFrame([cleaned_data])
    prediction = float(model.predict(input_df)[0])
    mae = float(metadata.get("best_metrics", {}).get("mae", 0.0))

    lower_estimate = max(0.0, prediction - mae)
    upper_estimate = prediction + mae

    return jsonify(
        {
            "success": True,
            "predicted_price": round(prediction, 2),
            "formatted_price": f"£{prediction:,.2f}",
            "confidence_range": {
                "low": f"£{lower_estimate:,.2f}",
                "high": f"£{upper_estimate:,.2f}",
            },
            "model_used": metadata.get("best_model"),
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
