"""California Housing as a raw table: eight numeric features (one with gaps) and one text column.

Source: 1990 U.S. census, Pace & Barry (1997), "Sparse Spatial Autoregressions", via StatLib;
CSV copy from github.com/ageron/handson-ml2, which adds the text column `ocean_proximity`.
Same features, same test set and same validation set as the previous regression lessons.
"""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from .config import DATA_PATH, DATA_URL, SEED, TEST_FRACTION, VAL_FRACTION, VAL_SEED

NUMERIC = ("income", "house_age", "rooms", "bedrooms", "population", "occupancy", "latitude", "longitude")
SKEWED = ("rooms", "bedrooms", "population", "occupancy")   # long right tails: we take their log
CATEGORICAL = "ocean"     # ocean_proximity: <1H OCEAN, INLAND, ISLAND, NEAR BAY, NEAR OCEAN


def load_dataframe() -> pd.DataFrame:
    """Download the CSV once (about 1.4 MB) into data/, then read it."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def raw_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per district. Nothing is filled or scaled here: that is the pipeline's job."""
    hh = df["households"]
    return pd.DataFrame({
        "income": df["median_income"],                 # in $10k
        "house_age": df["housing_median_age"],         # years (recorded up to 52)
        "rooms": df["total_rooms"] / hh,               # rooms per household
        "bedrooms": df["total_bedrooms"] / hh,         # bedrooms per household (207 gaps)
        "population": df["population"],                # people in the district
        "occupancy": df["population"] / hh,            # people per household
        "latitude": df["latitude"],
        "longitude": df["longitude"],
        "ocean": df["ocean_proximity"],                # text
    })


def target(df: pd.DataFrame) -> np.ndarray:
    """Median house value in dollars."""
    return df["median_house_value"].to_numpy(dtype=np.float64)


def split_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fit, val, test). Test = first 20% of a seed-42 shuffle (the previous lessons);
    validation = 20% of the remaining training districts (seed 0, as in Polynomial Regression)."""
    idx = np.random.default_rng(SEED).permutation(n)
    n_test = int(TEST_FRACTION * n)
    train, test = idx[n_test:], idx[:n_test]
    perm = np.random.default_rng(VAL_SEED).permutation(len(train))
    n_val = int(VAL_FRACTION * len(train))
    return train[perm[n_val:]], train[perm[:n_val]], test


def load_split() -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """{"fit": (table, y), "val": ..., "test": ..., "train": fit + val}. y in dollars."""
    df = load_dataframe()
    table, y = raw_table(df), target(df)
    fit, val, test = split_indices(len(df))
    parts = {"fit": fit, "val": val, "test": test, "train": np.concatenate([fit, val])}
    return {k: (table.iloc[i].reset_index(drop=True), y[i]) for k, i in parts.items()}
