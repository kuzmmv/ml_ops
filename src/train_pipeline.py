"""Batch-обучение Pipeline.

Запуск:
    python src/train_pipeline.py

Ожидаемые переменные окружения (задаются в env/.env):
    AWS_ACCESS_KEY_ID / ACCESS_KEY_ID
    AWS_SECRET_ACCESS_KEY / SECRET_ACCESS_KEY
    S3_BUCKET, S3_KEY, S3_ENDPOINT_URL (опционально)
    MODEL_PATH — куда сохранить model.pkl
                (по умолчанию <корень проекта>/models/model.pkl)

Результат:
    - model.pkl — обученный sklearn Pipeline
    - X_test.csv, y_test.csv — тестовая выборка рядом с model.pkl
"""

import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from pipeline import split_features_target, build_pipeline
from read_data import read_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"


def main():
    model_path = Path(
        os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    ).expanduser()
    # 1. Чтение данных из S3 (с fallback на data/train.csv)
    df = read_data()

    # 2. Подготовка признаков и целевой переменной
    X, y, numeric_features, categorical_features = split_features_target(df)

    # 3. Разделение на train / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Построение и обучение Pipeline
    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)

    # 5. Оценка на тестовой выборке
    predictions = pipeline.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print(f"Test RMSE: {rmse:.2f}")
    print(f"Test MAE:  {mae:.2f}")
    print(f"Test R2:   {r2:.3f}")

    # 6. Сохранение модели и тестовой выборки рядом с ней
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    print(f"Сохранена модель: {model_path}")

    X_test.to_csv(model_path.parent / "X_test.csv", index=False)
    y_test.to_frame("price").to_csv(
        model_path.parent / "y_test.csv", index=False
    )
    print("Сохранены X_test.csv и y_test.csv в:", model_path.parent)


if __name__ == "__main__":
    main()
