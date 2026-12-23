"""Shared settings: paths, seed, the question, the features, the values of C and gamma we try."""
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
TEST_FRACTION = 0.2       # same test set as the previous lessons (4,128 districts)
VAL_FRACTION = 0.2        # of the 16,512 training districts: 3,302 for validation, 13,210 to fit
VAL_SEED = 0

# The question. Same as the previous classification lessons: is the median house value above $200,000?
THRESHOLD = 200_000
FEATURES = ("income", "house_age", "latitude", "longitude")    # income in $10k, age in years, location in degrees
FEATURE_NAMES = ("median income", "house age", "latitude", "longitude")
INCOME_AGE = (0, 1)        # column indices
LAT_LON = (2, 3)

# The small example: 30 districts, clearly cheap or clearly expensive, that one straight line can separate.
CHEAP, EXPENSIVE = 100_000, 400_000
SMALL_N = 30
SMALL_MARGIN = 0.8         # the picture needs a street wide enough to see (standardized units)
SMALL_TILT = 0.3           # ... and tilted, so that both features matter in the picture
SMALL_TRIALS = 4000        # how many random samples to repeat the comparison on
SEPARATORS = 60            # other separating lines per sample

SOFT_N = 100               # the soft-margin picture: ordinary districts, no line separates them
SOFT_C = (0.1, 1.0, 100.0)

MAP_C = (1.0, 10.0, 100.0)
MAP_GAMMA = (1.0, 10.0, 100.0, 1000.0, 10000.0)
ALL_C = (1.0, 10.0)
ALL_GAMMA = (0.1, 0.3, 1.0, 3.0, 10.0)
RAW_GAMMA = (0.001, 0.01, 0.1, 1.0, 10.0)
GD_STEPS = 2000            # logistic regression (earlier lesson), for comparison
GD_LR = 0.5
GRID = 200                 # resolution of the decision-region images
WORKERS = 4                # independent fits run side by side

# Results of the two previous lessons (same districts, same split), quoted for comparison only.
EARLIER = {"map_val_logistic": 0.695639, "map_val_tree": 0.852514, "map_val_knn": 0.886130, "all_val_knn": 0.828589,
           "test_tree": 0.874031, "test_knn": 0.880572}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
