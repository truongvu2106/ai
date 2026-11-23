"""California Housing: one feature (median income) and one target (median house value).

Source: 1990 U.S. census, Pace & Barry (1997), "Sparse Spatial Autoregressions",
via the StatLib repository; CSV copy from github.com/ageron/handson-ml2.
"""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import DATA_PATH, DATA_URL, INCOME_UNIT, PRICE_UNIT, SEED, TEST_FRACTION


def load_dataframe() -> pd.DataFrame:
    """Download the CSV once (about 1.4 MB) into data/, then read it."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def split_indices(n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle with a seeded generator: the first 20% are the test set."""
    idx = np.random.default_rng(seed).permutation(n)
    n_test = int(TEST_FRACTION * n)
    return idx[n_test:], idx[:n_test]


def xy_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """x = median income in $10,000, y = median house value in $100,000."""
    x = (df["median_income"].to_numpy() * 10_000 / INCOME_UNIT).astype(np.float32)
    y = (df["median_house_value"].to_numpy() / PRICE_UNIT).astype(np.float32)
    return x, y


def load_split(device: torch.device | str = "cpu"):
    """Tensors of shape [n, 1]: x_train, y_train, x_test, y_test."""
    x, y = xy_arrays(load_dataframe())
    train, test = split_indices(len(x))

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a).unsqueeze(1).to(device)

    return t(x[train]), t(y[train]), t(x[test]), t(y[test])


def get_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, device: torch.device) -> DataLoader:
    """Mini-batches for the challenge in the notebook (the lesson itself uses the full batch)."""
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(x.cpu(), y.cpu()), batch_size=batch_size, shuffle=True,
                      generator=g, pin_memory=(device.type == "cuda"))


def same_income_groups(df: pd.DataFrame, income_usd: float = 40_000, band_usd: float = 100,
                       groups: tuple[str, ...] = ("INLAND", "NEAR BAY")) -> dict[str, pd.DataFrame]:
    """Districts with (almost) the same income, split by location."""
    inc = df["median_income"] * 10_000
    near = df[(inc - income_usd).abs() <= band_usd]
    return {g: near[near["ocean_proximity"] == g] for g in groups}
