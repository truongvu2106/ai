"""California Housing as a raw table: eight numeric features (one with gaps) and one text column.

Source: 1990 U.S. census, Pace & Barry (1997), "Sparse Spatial Autoregressions", via StatLib;
CSV copy from github.com/ageron/handson-ml2, which adds the text column `ocean_proximity`.
The eight numeric features are the ones of the previous regression lessons.
"""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from .config import DATA_PATH, DATA_URL, PRICE_UNIT, SEED, TEST_FRACTION

NUMERIC = ("income", "house_age", "rooms", "bedrooms", "population", "occupancy", "latitude", "longitude")
CATEGORICAL = "ocean"     # ocean_proximity: <1H OCEAN, INLAND, ISLAND, NEAR BAY, NEAR OCEAN


def load_dataframe() -> pd.DataFrame:
    """Download the CSV once (about 1.4 MB) into data/, then read it."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def split_indices(n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle with a seeded generator: the first 20% are the test set (same as the previous lessons)."""
    idx = np.random.default_rng(seed).permutation(n)
    n_test = int(TEST_FRACTION * n)
    return idx[n_test:], idx[:n_test]


def raw_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per district. Nothing is filled or scaled here: that is the job of the Preprocessor.
    `bedrooms` is missing (NaN) in 207 districts; `ocean` is text."""
    hh = df["households"]
    return pd.DataFrame({
        "income": df["median_income"],                 # in $10k
        "house_age": df["housing_median_age"],         # years
        "rooms": df["total_rooms"] / hh,               # rooms per household
        "bedrooms": df["total_bedrooms"] / hh,         # bedrooms per household (has gaps)
        "population": df["population"],                # people in the district
        "occupancy": df["population"] / hh,            # people per household
        "latitude": df["latitude"],
        "longitude": df["longitude"],
        "ocean": df["ocean_proximity"],                # text
    })


def target(df: pd.DataFrame) -> np.ndarray:
    """Median house value in $100,000."""
    return (df["median_house_value"].to_numpy() / PRICE_UNIT).astype(np.float64)


def load_split():
    """(table_train, y_train, table_test, y_test): 16,512 and 4,128 districts."""
    df = load_dataframe()
    train, test = split_indices(len(df))
    table, y = raw_table(df), target(df)
    return (table.iloc[train].reset_index(drop=True), y[train],
            table.iloc[test].reset_index(drop=True), y[test])
