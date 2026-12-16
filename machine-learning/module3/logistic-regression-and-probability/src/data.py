"""California Housing districts with labels made from the price.

Source: 1990 U.S. census, Pace & Barry (1997), "Sparse Spatial Autoregressions", via StatLib;
CSV copy from github.com/ageron/handson-ml2. Same districts, same test set and same validation set
as the regression lessons: only the question changes, from "how much?" to "which category?".
"""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from .config import BANDS, DATA_PATH, DATA_URL, SEED, TEST_FRACTION, VAL_FRACTION, VAL_SEED


def load_dataframe() -> pd.DataFrame:
    """Download the CSV once (about 1.4 MB) into data/, then read it."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "income": df["median_income"],             # median household income, in $10k
        "house_age": df["housing_median_age"],     # years (recorded up to 52)
    })


def binary_label(price, threshold):
    """1 = "yes, above the threshold", 0 = "no". A category, not a number."""
    return (price > threshold).astype(np.int64)


def band_label(price, edges=BANDS):
    """0, 1, 2, 3 = the price band. The integers are names, not quantities."""
    return np.digitize(price, edges).astype(np.int64)


def split_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fit, val, test), exactly as in the regression lessons."""
    idx = np.random.default_rng(SEED).permutation(n)
    n_test = int(TEST_FRACTION * n)
    train, test = idx[n_test:], idx[:n_test]
    perm = np.random.default_rng(VAL_SEED).permutation(len(train))
    n_val = int(VAL_FRACTION * len(train))
    return train[perm[n_val:]], train[perm[:n_val]], test


def load_split() -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """{"fit": (features, price), "val": ..., "test": ..., "train": fit + val}. Price in dollars."""
    df = load_dataframe()
    x, price = features(df), df["median_house_value"].to_numpy(dtype=np.float64)
    fit, val, test = split_indices(len(df))
    parts = {"fit": fit, "val": val, "test": test, "train": np.concatenate([fit, val])}
    return {k: (x.iloc[i].reset_index(drop=True), price[i]) for k, i in parts.items()}
