import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join("data", "uk_housing_data.csv")
MODEL_PATH = os.path.join("models", "best_house_price_model.joblib")
METRICS_PATH = os.path.join("models", "model_metrics.json")

FEATURES = [
    "location",
    "property_type",
    "bedrooms",
    "bathrooms",
    "floor_area",
    "property_age",
]
TARGET = "price"


def generate_synthetic_uk_dataset(filepath: str, n_samples: int = 1200) -> pd.DataFrame:
    """Generates a realistic UK housing dataset if no CSV file is provided."""
    rng = np.random.default_rng(42)

    locations = ["London", "Manchester", "Birmingham", "Leeds", "Bristol", "Edinburgh"]
    location_base = {
        "London": 420000,
        "Bristol": 280000,
        "Edinburgh": 270000,
        "Manchester": 220000,
        "Birmingham": 205000,
        "Leeds": 195000,
    }

    property_types = ["Detached", "Semi-Detached", "Terraced", "Flat"]
    type_multiplier = {
        "Detached": 1.35,
        "Semi-Detached": 1.12,
        "Terraced": 0.95,
        "Flat": 0.82,
    }

    loc_col = rng.choice(locations, size=n_samples, p=[0.25, 0.18, 0.17, 0.15, 0.13, 0.12])
    type_col = rng.choice(property_types, size=n_samples, p=[0.22, 0.30, 0.28, 0.20])
    bedrooms = rng.integers(1, 6, size=n_samples)
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, size=n_samples), 1, 4)
    floor_area = np.round(bedrooms * 28 + rng.normal(35, 12, size=n_samples), 1)
    floor_area = np.clip(floor_area, 32, 320)
    property_age = rng.integers(0, 120, size=n_samples)

    prices = []
    for loc, ptype, bed, bath, area, age in zip(
        loc_col, type_col, bedrooms, bathrooms, floor_area, property_age
    ):
        base = location_base[loc] * type_multiplier[ptype]
        value = (
            base
            + (bed * 24000)
            + (bath * 14000)
            + (area * 1650)
            - (age * 450)
            + rng.normal(0, 22000)
        )
        prices.append(round(max(value, 85000), 2))

    df = pd.DataFrame(
        {
            "location": loc_col,
            "property_type": type_col,
            "bedrooms": bedrooms.astype(float),
            "bathrooms": bathrooms.astype(float),
            "floor_area": floor_area.astype(float),
            "property_age": property_age.astype(float),
            "price": prices,
        }
    )

    for col in ["bedrooms", "bathrooms", "floor_area", "property_age", "location"]:
        missing_idx = rng.choice(df.index, size=int(0.02 * n_samples), replace=False)
        df.loc[missing_idx, col] = np.nan

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"[INFO] Generated sample dataset at {filepath} ({len(df)} rows).")
    return df


def load_or_create_data(filepath: str) -> pd.DataFrame:
    if os.path.exists(filepath):
        print(f"[INFO] Loading dataset from {filepath}...")
        df = pd.read_csv(filepath)
    else:
        print(f"[WARN] Dataset not found at {filepath}. Creating sample UK dataset...")
        df = generate_synthetic_uk_dataset(filepath)

    required_cols = set(FEATURES + [TARGET])
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    df = df.dropna(subset=[TARGET]).copy()
    return df


def build_preprocessor() -> ColumnTransformer:
    categorical_features = ["location", "property_type"]
    numeric_features = ["bedrooms", "bathrooms", "floor_area", "property_age"]

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, categorical_features),
            ("num", numeric_transformer, numeric_features),
        ]
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def main():
    df = load_or_create_data(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Ridge Regression": Ridge(alpha=10.0, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=16, random_state=42, n_jobs=-1
        ),
    }

    results = {}
    trained_pipelines = {}

    for name, regressor in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", regressor),
            ]
        )
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        results[name] = metrics
        trained_pipelines[name] = pipeline
        print(
            f"[RESULT] {name} -> MAE: £{metrics['mae']:,.2f} | "
            f"RMSE: £{metrics['rmse']:,.2f} | R²: {metrics['r2']:.4f}"
        )

    best_model_name = min(results, key=lambda m: results[m]["mae"])
    best_pipeline = trained_pipelines[best_model_name]
    best_metrics = results[best_model_name]

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    valid_locations = sorted(df["location"].dropna().unique().tolist())
    valid_property_types = sorted(df["property_type"].dropna().unique().tolist())

    metadata = {
        "best_model": best_model_name,
        "best_metrics": best_metrics,
        "all_models": results,
        "dataset_rows": int(len(df)),
        "valid_locations": valid_locations,
        "valid_property_types": valid_property_types,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[SUCCESS] Selected '{best_model_name}' (Lowest MAE: £{best_metrics['mae']:,.2f})")
    print(f"[SUCCESS] Model saved to {MODEL_PATH}")
    print(f"[SUCCESS] Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
