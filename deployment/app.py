import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"

app = FastAPI(
    title="House Price Prediction API",
    description="Local API serving the best model selected by the MLOps pipeline.",
    version="1.0.0",
)

model = None
metadata = {}


@app.on_event("startup")
def load_model():
    global model, metadata
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Download the best-house-price-model "
            "artifact from a successful GitHub Actions run and extract it into models/."
        )
    model = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text())


class HouseFeatures(BaseModel):
    area: float = Field(gt=0)
    bedrooms: int = Field(ge=0)
    bathrooms: int = Field(ge=0)
    age: int = Field(ge=0)


@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}


@app.get("/model-info")
def model_info():
    return metadata or {"message": "Model metadata is unavailable."}


@app.post("/predict")
def predict_price(features: HouseFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    row = pd.DataFrame([features.model_dump()])
    prediction = float(model.predict(row)[0])
    return {"predicted_price": round(prediction, 2), "currency": "INR"}
