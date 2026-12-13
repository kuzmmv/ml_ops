"""Тесты чтения и подготовки данных."""

import pandas as pd
from botocore.exceptions import ClientError

import src.read_data as read_data_module
from src.pipeline import split_features_target
from src.read_data import read_data


def test_split_features_target_drops_service_columns(small_df):
    X, y, numeric_features, categorical_features = split_features_target(small_df)

    assert "price" not in X.columns
    assert "listing_id" not in X.columns
    assert "snapshot_date" not in X.columns
    assert len(X) == len(y) == len(small_df)


def test_split_features_target_feature_types(small_df):
    _, _, numeric_features, categorical_features = split_features_target(small_df)

    assert set(numeric_features) == {
        "latitude", "longitude", "accommodates", "bathrooms",
        "bedrooms", "beds", "minimum_nights",
    }
    assert set(categorical_features) == {
        "neighbourhood_cleansed", "property_type", "room_type",
    }


def test_read_data_falls_back_to_local_csv(monkeypatch, tmp_path, small_df):
    """При ошибке S3 read_data читает локальный CSV."""

    def fail_s3(*args, **kwargs):
        raise ClientError({"Error": {"Code": "403", "Message": "denied"}}, "GetObject")

    monkeypatch.setattr(read_data_module, "read_s3_csv", fail_s3)

    local_csv = tmp_path / "listings.csv"
    small_df.to_csv(local_csv, index=False)

    df = read_data(local_path=local_csv)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(small_df)
    assert list(df.columns) == list(small_df.columns)
