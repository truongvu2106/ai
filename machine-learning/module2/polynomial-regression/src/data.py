"""California Housing: eight numeric features, median gaps filled from the fitting set.

Source: 1990 U.S. census, Pace & Barry (1997), "Sparse Spatial Autoregressions", via StatLib;
CSV copy from github.com/ageron/handson-ml2. Same features and same test set as the previous lessons.
This lesson also needs a validation set, cut from the training districts.
"""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd
import torch

from .config import DATA_PATH, DATA_URL, PRICE_UNIT, SEED, TEST_FRACTION, VAL_FRACTION, VAL_SEED

NUMERIC = ("income", "house_age", "rooms", "bedrooms", "population", "occupancy", "latitude", "longitude")


def load_dataframe() -> pd.DataFrame:
    """Download the CSV once (about 1.4 MB) into data/, then read it."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def split_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fit, val, test). The test set is the one of the previous lessons; validation comes out of training."""
    idx = np.random.default_rng(SEED).permutation(n)
    n_test = int(TEST_FRACTION * n)
    train, test = idx[n_test:], idx[:n_test]
    perm = np.random.default_rng(VAL_SEED).permutation(len(train))
    n_val = int(VAL_FRACTION * len(train))
    return train[perm[n_val:]], train[perm[:n_val]], test


def features(df: pd.DataFrame) -> pd.DataFrame:
    hh = df["households"]
    return pd.DataFrame({
        "income": df["median_income"],                 # in $10k
        "house_age": df["housing_median_age"],         # years
        "rooms": df["total_rooms"] / hh,               # rooms per household
        "bedrooms": df["total_bedrooms"] / hh,         # bedrooms per household (207 gaps)
        "population": df["population"],
        "occupancy": df["population"] / hh,            # people per household
        "latitude": df["latitude"],
        "longitude": df["longitude"],
    })


def load_split() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{"fit": (x, y), "val": (x, y), "test": (x, y)}: x has the eight features (float64), y is in $100,000.
    Gaps in `bedrooms` are filled with the median of the fitting set (the rule of the previous lesson)."""
    df = load_dataframe()
    x = features(df).to_numpy(dtype=np.float64)
    y = df["median_house_value"].to_numpy(dtype=np.float64) / PRICE_UNIT
    fit, val, test = split_indices(len(df))
    median = np.nanmedian(x[fit], axis=0)
    x = np.where(np.isnan(x), median, x)
    return {name: (torch.tensor(x[i]), torch.tensor(y[i]).unsqueeze(1))
            for name, i in (("fit", fit), ("val", val), ("test", test))}


def column(x: torch.Tensor, name: str) -> torch.Tensor:
    """One feature as an (n, 1) column."""
    return x[:, [NUMERIC.index(name)]]
