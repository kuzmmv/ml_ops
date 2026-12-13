"""Тесты sklearn Pipeline: преобразования и предсказания."""

import pickle

import numpy as np
from src.pipeline import build_pipeline, split_features_target


def _fit_small_pipeline(small_df):
    X, y, numeric_features, categorical_features = split_features_target(small_df)
    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X, y)
    return pipeline, X


def test_pipeline_has_preprocessor_and_model(small_df):
    pipeline, _ = _fit_small_pipeline(small_df)

    assert list(pipeline.named_steps) == ["prepare", "model"]


def test_pipeline_predict_count_matches_input(small_df):
    pipeline, X = _fit_small_pipeline(small_df)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()


def test_pipeline_handles_unseen_category(small_df):
    """OneHotEncoder(handle_unknown='ignore') не падает на новой категории."""
    pipeline, X = _fit_small_pipeline(small_df)

    X_new = X.head(3).copy()
    X_new["room_type"] = "Brand new room type"
    predictions = pipeline.predict(X_new)

    assert len(predictions) == 3


def test_pipeline_pickle_roundtrip_preserves_predictions(small_df, tmp_path):
    """Сохранение/загрузка Pipeline не меняет предсказания."""
    pipeline, X = _fit_small_pipeline(small_df)

    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    with model_path.open("rb") as file:
        loaded = pickle.load(file)

    np.testing.assert_allclose(pipeline.predict(X), loaded.predict(X))
