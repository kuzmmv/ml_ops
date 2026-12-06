"""Оценка сохранённого Pipeline на тестовой выборке.

Запуск:
    python src/evaluate_pipeline.py src/X_test.csv src/y_test.csv --pipeline src/model.pkl
"""

import argparse
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def main():
    parser = argparse.ArgumentParser(
        description="Оценка сохранённого Pipeline без повторного обучения"
    )
    parser.add_argument("features", type=Path, help="CSV с признаками тестовой выборки")
    parser.add_argument("targets", type=Path, help="CSV с целевой переменной price")
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=Path(__file__).resolve().parent / "model.pkl",
        help="Путь к pickle-файлу с обученным Pipeline",
    )
    args = parser.parse_args()

    for path in [args.features, args.targets, args.pipeline]:
        if not path.is_file():
            parser.error(f"Файл не найден: {path}")

    with args.pipeline.open("rb") as file:
        pipeline = pickle.load(file)

    X_test = pd.read_csv(args.features)
    y_test = pd.read_csv(args.targets)["price"]

    predictions = pipeline.predict(X_test)

    print("Объектов в тесте:", len(y_test))
    print(f"RMSE: {float(np.sqrt(mean_squared_error(y_test, predictions))):.2f}")
    print(f"MAE:  {mean_absolute_error(y_test, predictions):.2f}")
    print(f"R2:   {r2_score(y_test, predictions):.3f}")

    comparison = pd.DataFrame({
        "correct": y_test.values,
        "predicted": predictions,
    }).head(5)
    print("Первые 5 предсказаний:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
