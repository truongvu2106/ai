"""Shared settings: paths, seed, split sizes, degrees, device."""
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
TEST_FRACTION = 0.2       # same test set as the previous regression lessons (4,128 districts)
VAL_FRACTION = 0.2        # of the 16,512 training districts: 3,302 for validation, 13,210 to fit
VAL_SEED = 0
PRICE_UNIT = 100_000      # y in $100,000, as in the previous lessons

FEATURE = "latitude"      # the one-feature story: price against latitude
MAX_DEGREE = 10           # degrees 0..10 (past 10, even standardized powers are too close to parallel: solvers disagree)
SHOW_DEGREES = (1, 2, 3, 6)

SMALL_N = 20              # a tiny training set: 20 districts
SMALL_SEED = 15           # which 20 districts are drawn on screen (the repeats show it is not luck)
SMALL_DEGREES = (1, 2, 12)
SMALL_REPEATS = 200       # repeat with fresh random samples to show it is not luck
SIZES = (20, 200, 2000)   # training-set sizes for "more data, more degree"
SIZE_REPEATS = 50

MULTI_MAX_DEGREE = 4      # all eight features: degrees 1..4
GD_DEGREES = (1, 2, 3, 4, 5, 6)
GD_MAX_STEPS = 20_000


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
