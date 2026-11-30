"""Shared settings: paths, seed, hyperparameters, device."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

LESSON_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LESSON_DIR / "data"
DATA_PATH = DATA_DIR / "housing.csv"
DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
OUTPUT_DIR = LESSON_DIR / "outputs"
RESULTS_PATH = OUTPUT_DIR / "results.json"
HISTORY_PATH = OUTPUT_DIR / "history.npz"
MODELS_DIR = OUTPUT_DIR / "models"

SEED = 42
TEST_FRACTION = 0.2       # same split as the previous regression lessons
EPOCHS = 1000             # full batch: one epoch = one gradient step
LR = 0.1                  # works on scaled features; blows up on raw ones
PRICE_UNIT = 100_000      # y in $100,000, as in the previous lessons

# Raw features: the largest learning rate that stays stable is 2 / (largest Hessian eigenvalue).
# We train at this fraction of it, so the raw model gets the best stable chance we can give it.
RAW_LR_FRACTION = 0.9

# The two-feature picture (contours and gradient-descent paths): income and house age,
# each run at its best fixed learning rate 2 / (λmax + λmin).
PAIR = ("income", "house_age")
PAIR_STEPS = 60


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(verbose: bool = False) -> torch.device:
    """Use an NVIDIA GPU (CUDA) when PyTorch sees one, otherwise the CPU (fast enough here)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            print(f"Using GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
    else:
        device = torch.device("cpu")
        if verbose:
            print("CUDA not available, using CPU")
    return device
