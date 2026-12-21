"""Shared settings: paths, seed, the question, the features, the tree settings we try, device."""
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

# The question. Same as the Classification and Logistic Regression lessons: is the median house value above $200,000?
THRESHOLD = 200_000
FEATURES = ("income", "house_age", "latitude", "longitude")    # income in $10k, age in years, location in degrees
FEATURE_NAMES = ("median income", "house age", "latitude", "longitude")
INCOME_AGE = (0, 1)        # column indices: the two features of the previous lessons
LAT_LON = (2, 3)           # where the district is

CRITERION = "gini"         # the split score; "entropy" is compared in train.py
DEPTHS = tuple(range(1, 25))            # max_depth values for the depth sweep (the full tree is 24 deep)
MIN_LEAF_GRID = (1, 2, 5, 10, 20, 50, 100)   # min_samples_leaf values tried on validation
SHAKE_SHARE = 0.05         # instability: refit after dropping 5% of the fitting districts at random
SHAKE_RUNS = 5
GD_STEPS = 2000            # logistic regression (previous lesson), for comparison
GD_LR = 0.5
GRID = 200                 # resolution of the decision-region images exported for the video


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
