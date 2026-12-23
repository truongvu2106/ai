"""Shared settings: paths, seed, the question, the features, the values of k we try, device."""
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
INCOME_AGE = (0, 1)        # column indices
LAT_LON = (2, 3)           # where the district is: "neighbors" in the everyday sense

# k is odd, so two classes can never tie.
K_GRID = (1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 101, 201, 501, 1001, 3001)
NOISE_DIMS = (0, 1, 2, 4, 8, 16, 32, 64)     # useless random features added to the four real ones
CONTRAST_DIMS = (1, 2, 4, 8, 16, 32, 64, 128, 256)   # distance concentration on pure Gaussian data
GD_STEPS = 2000            # logistic regression (earlier lesson), for comparison
GD_LR = 0.5
GRID = 200                 # resolution of the decision-region images

# Results of the Decision Trees lesson (same districts, same split), quoted for comparison only.
TREE_LESSON = {"map_val_12_levels": 0.852514, "val_acc": 0.862205, "test_acc": 0.874031, "test_log_loss": 1.18}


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
