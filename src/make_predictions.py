"""Генерация CSV с предсказаниями обученного Pipeline для Streamlit.

Запуск:
    python src/make_predictions.py

По умолчанию загружает models/model.pkl и models/X_test.csv, а результат
сохраняет в data/predictions.csv. Обучение не выполняется.
"""

import argparse
import pickle
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
DEFAULT_FEATURES_PATH = PROJECT_ROOT / "models" / "X_test.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "predictions.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Получение предсказаний сохранённого Pipeline без обучения"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Путь к model.pkl",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURES_PATH,
        help="CSV с признаками для инференса",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Куда сохранить CSV с колонкой prediction",
    )
    args = parser.parse_args()

    for path in (args.model, args.features):
        if not path.is_file():
            parser.error(f"Файл не найден: {path}")

    with args.model.open("rb") as file:
        pipeline = pickle.load(file)

    features = pd.read_csv(args.features)
    predictions = pipeline.predict(features)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prediction": predictions}).to_csv(args.output, index=False)

    print(f"Объектов: {len(predictions)}")
    print(f"Предсказания сохранены: {args.output}")


if __name__ == "__main__":
    main()
