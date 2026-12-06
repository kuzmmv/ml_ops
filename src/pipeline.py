"""
Построение sklearn Pipeline для регрессии цены Airbnb.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def split_features_target(
        df: pd.DataFrame,
        target: str = "price"
):
    drop_cols = ["listing_id", "snapshot_date"]
    X = df.drop(columns=drop_cols + [target])
    y = df[target]
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    return X, y, numeric_features, categorical_features


def build_pipeline(
        numeric_features: list[str],
        categorical_features: list[str],
        random_state: int = 42
):
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_features),
        ("category", categorical_pipeline, categorical_features),
    ], remainder="drop")

    return Pipeline([
        ("prepare", preprocessor),
        ("model", GradientBoostingRegressor(n_estimators=200, random_state=random_state)),
    ], memory=None)
