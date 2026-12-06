"""FastAPI-приложение для инференса обученного Pipeline.

Ожидает переменную окружения MODEL_PATH (по умолчанию /app/models/model.pkl).
Endpoint POST /predict принимает JSON вида:
    {"data": [{"latitude": 51.5, "longitude": -0.1, ...}, ...]}
и возвращает {"predictions": [price1, price2, ...]}.
"""

import os
import pickle
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.environ.get("MODELS_PATH", "/app/models/model.pkl"))

app = FastAPI(title="MLOps Predictions API")

model = None
expected_columns: List[str] = []


@app.on_event("startup")
def load_model():
    global model, expected_columns
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Модель не найдена: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    expected_columns = list(getattr(model, "feature_names_in_", []))
    print(f"Модель загружена: {MODEL_PATH}")
    print(f"Ожидаемые колонки: {expected_columns}")


class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]


@app.post("/predict")
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    df = pd.DataFrame(request.data)

    if expected_columns:
        missing = set(expected_columns) - set(df.columns)
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Отсутствуют обязательные колонки: {sorted(missing)}",
            )
        df = df[expected_columns]

    predictions = model.predict(df)
    return {"predictions": predictions.tolist()}
