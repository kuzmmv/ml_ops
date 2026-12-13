"""Тесты FastAPI /predict через TestClient (без Docker и без S3)."""

import importlib.util
import pickle
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.pipeline import build_pipeline, split_features_target

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_PATH = PROJECT_ROOT / "docker" / "api.py"


@pytest.fixture()
def api_client(monkeypatch, tmp_path, small_df):
    """Обучает крошечный Pipeline, сохраняет его и поднимает API с этой моделью."""
    X, y, numeric_features, categorical_features = split_features_target(small_df)
    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X, y)

    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    monkeypatch.setenv("MODEL_PATH", str(model_path))

    spec = importlib.util.spec_from_file_location("api_under_test", API_PATH)
    api_module = importlib.util.module_from_spec(spec)
    sys.modules["api_under_test"] = api_module
    spec.loader.exec_module(api_module)

    with TestClient(api_module.app) as client:
        yield client, X


def test_predict_returns_predictions(api_client):
    client, X = api_client
    payload = {"data": X.head(3).to_dict(orient="records")}

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 3
    assert all(isinstance(p, float) for p in predictions)


def test_predict_rejects_missing_columns(api_client):
    client, _ = api_client

    response = client.post("/predict", json={"data": [{"latitude": 51.5}]})

    assert response.status_code == 400
    assert "Отсутствуют обязательные колонки" in response.json()["detail"]
