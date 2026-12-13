"""Общие фикстуры и настройка путей для тестов."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture()
def small_df() -> pd.DataFrame:
    """Небольшой синтетический датасет со схемой данных Airbnb."""
    rng = np.random.default_rng(42)
    n = 40
    return pd.DataFrame({
        "listing_id": [f"id_{i}" for i in range(n)],
        "snapshot_date": ["2024-01-01"] * n,
        "latitude": rng.uniform(51.4, 51.6, n),
        "longitude": rng.uniform(-0.2, 0.0, n),
        "accommodates": rng.integers(1, 8, n),
        "bathrooms": rng.integers(1, 3, n).astype(float),
        "bedrooms": rng.integers(1, 4, n).astype(float),
        "beds": rng.integers(1, 5, n).astype(float),
        "minimum_nights": rng.integers(1, 7, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["Camden", "Southwark", "Hackney"], n),
        "property_type": rng.choice(["Entire home", "Entire rental unit"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(50, 500, n).round(2),
    })
