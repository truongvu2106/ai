"""Shared settings: paths, seed, the questions we ask, training settings, device."""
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
TEST_FRACTION = 0.2       # same test set as the regression lessons (4,128 districts)
VAL_FRACTION = 0.2        # of the 16,512 training districts: 3,302 for validation, 13,210 to fit
VAL_SEED = 0              # same validation set as the regression project

# The questions. Same as the Classification lesson: the price (a number) becomes a label (a category).
THRESHOLD = 200_000                     # yes/no: is the median house value above $200,000?
RARE_THRESHOLD = 400_000                # a rarer yes/no question: above $400,000?
BANDS = (100_000, 200_000, 300_000)     # four price bands: <100k, 100-200k, 200-300k, >300k
BAND_NAMES = ("under $100k", "$100k-200k", "$200k-300k", "over $300k")
FEATURES_1D = ("income",)
FEATURES_2D = ("income", "house_age")

GD_STEPS = 2000           # full-batch gradient descent on standardized inputs
GD_LR = 0.5               # cross-entropy is convex: a large, safe step
MSE_LR = 0.1              # the step size of the Classification lesson's MSE model
CALIB_BINS = 10           # reliability diagram: 10 equal-width probability bins
LOW_CUT = 0.2             # a lower decision threshold for the rare question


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
