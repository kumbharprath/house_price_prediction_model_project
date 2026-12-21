import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "house_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Use a local file-based tracking store. In GitHub Actions, mlruns/ is uploaded
# as a workflow artifact so experiment history can be inspected/downloaded.
mlflow.set_tracking_uri((ROOT / "mlruns").resolve().as_uri())
mlflow.set_experiment("House Price Prediction")

data = pd.read_csv(DATA_PATH)
required = {"area", "bedrooms", "bathrooms", "age", "price"}
missing = required - set(data.columns)
if missing:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
if data[list(required)].isnull().any().any():
    raise ValueError("Dataset contains missing values in required columns.")

X = data[["area", "bedrooms", "bathrooms", "age"]] #Features
y = data["price"] #Label
if len(data) < 8:
    raise ValueError("At least 8 rows are required for this demo.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

models = {
    "linear_regression": LinearRegression(),
    "decision_tree": DecisionTreeRegressor(max_depth=5, random_state=42),
    "random_forest": RandomForestRegressor(
        n_estimators=100, max_depth=5, random_state=42, n_jobs=-1
    ),
}

results = []
print(f"Loaded {len(data)} rows from {DATA_PATH}")

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        rmse = float(mean_squared_error(y_test, predictions) ** 0.5)
        mae = float(mean_absolute_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))

        mlflow.log_param("model_name", name)
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("testing_rows", len(X_test))
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.sklearn.log_model(model, artifact_path="model")

        results.append({
            "name": name, "rmse": rmse, "mae": mae, "r2": r2, "model": model
        })
        print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.4f}")

best = min(results, key=lambda item: item["rmse"])
joblib.dump(best["model"], MODEL_DIR / "best_model.joblib")

metadata = {
    "model_name": best["name"],
    "selection_metric": "rmse",
    "rmse": best["rmse"],
    "mae": best["mae"],
    "r2": best["r2"],
    "feature_names": list(X.columns),
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
}
(MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

print("\nModel comparison (lowest RMSE wins):")
for item in sorted(results, key=lambda item: item["rmse"]):
    print(f"  {item['name']}: RMSE={item['rmse']:.2f}")
print(f"\nSelected: {best['name']}")
print(f"Saved model: {MODEL_DIR / 'best_model.joblib'}")
