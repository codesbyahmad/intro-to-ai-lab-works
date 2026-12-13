"""FastAPI REST API serving the trained diabetes classification model."""

import pickle
import warnings
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.exceptions import InconsistentVersionWarning

MODEL_PATH = Path(__file__).resolve().parent / "Mymdoel.pkl"

with warnings.catch_warnings():
    warnings.simplefilter("ignore", InconsistentVersionWarning)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

if not hasattr(model, "multi_class"):
    model.multi_class = "auto"

FEATURES = list(model.feature_names_in_)

app = FastAPI(title="Diabetes Predictor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    Glucose: float
    BloodPressure: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float


@app.get("/")
def home():
    return {"message": "Diabetes API is Running. /docs for API documentation."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame([req.model_dump()])[FEATURES]
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])
    return {
        "predicted_label": pred,
        "prediction": "Diabetic" if pred == 1 else "Not Diabetic",
        "probability": round(prob, 3),
    }
