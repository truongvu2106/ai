"""California Housing with eight features per district.

Source: 1990 U.S. census, Pace & Barry (1997), "Sparse Spatial Autoregressions", via StatLib;
CSV copy from github.com/ageron/handson-ml2. The eight features follow scikit-learn's
`fetch_california_housing` (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup,
Latitude, Longitude), computed from the CSV's totals per household.
"""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd
import torch

from .config import DATA_PATH, DATA_URL, PRICE_UNIT, SEED, TEST_FRACTION

# (column name, what it means, unit)
FEATURES = (
    ("income", "median income", "$10k"),
    ("house_age", "median house age", "years"),
    ("rooms", "rooms per household", "rooms"),
    ("bedrooms", "bedrooms per household", "bedrooms"),
    ("population", "people in the district", "people"),
    ("occupancy", "people per household", "people"),
    ("latitude", "latitude (north)", "degrees"),
    ("longitude", "longitude (east)", "degrees"),
)
FEATURE_NAMES = tuple(f[0] for f in FEATURES)


def load_dataframe() -> pd.DataFrame:
    """Download the CSV once (about 1.4 MB) into data/, then read it."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def split_indices(n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle with a seeded generator: the first 20% are the test set (same as the previous lesson)."""
    idx = np.random.default_rng(seed).permutation(n)
    n_test = int(TEST_FRACTION * n)
    return idx[n_test:], idx[:n_test]


def feature_frame(df: pd.DataFrame, train_idx: np.ndarray | None = None) -> pd.DataFrame:
    """One row per district, one column per feature. 207 districts have no bedroom count:
    they get the median of the training set (never a statistic of the test set)."""
    hh = df["households"]
    f = pd.DataFrame({
        "income": df["median_income"],                 # already in $10k
        "house_age": df["housing_median_age"],
        "rooms": df["total_rooms"] / hh,
        "bedrooms": df["total_bedrooms"] / hh,
        "population": df["population"],
        "occupancy": df["population"] / hh,
        "latitude": df["latitude"],
        "longitude": df["longitude"],
    })
    ref = f if train_idx is None else f.iloc[train_idx]
    return f.fillna(ref.median())


def xy_arrays(df: pd.DataFrame, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X: [n, 8] raw features; y: median house value in $100,000."""
    x = feature_frame(df, train_idx)[list(FEATURE_NAMES)].to_numpy(np.float32)
    y = (df["median_house_value"].to_numpy() / PRICE_UNIT).astype(np.float32)
    return x, y


def load_split(device: torch.device | str = "cpu"):
    """Tensors: x_train [16512, 8], y_train [16512, 1], x_test [4128, 8], y_test [4128, 1]."""
    df = load_dataframe()
    train, test = split_indices(len(df))
    x, y = xy_arrays(df, train)

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a).to(device)

    return t(x[train]), t(y[train]).unsqueeze(1), t(x[test]), t(y[test]).unsqueeze(1)


def same_income_groups(df: pd.DataFrame, income_usd: float = 40_000, band_usd: float = 100,
                       groups: tuple[str, ...] = ("INLAND", "NEAR BAY")) -> dict[str, np.ndarray]:
    """Row indices of districts with (almost) the same income, split by location (from the previous lesson)."""
    inc = df["median_income"] * 10_000
    near = (inc - income_usd).abs() <= band_usd
    return {g: np.flatnonzero(near & (df["ocean_proximity"] == g)) for g in groups}
