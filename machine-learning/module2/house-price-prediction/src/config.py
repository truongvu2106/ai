"""Shared settings: paths, seed, split sizes, the model ladder, device."""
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
PIPELINE_PATH = MODELS_DIR / "house_price_pipeline.pt"

SEED = 42
TEST_FRACTION = 0.2       # same test set as the previous regression lessons (4,128 districts)
VAL_FRACTION = 0.2        # of the 16,512 training districts: 3,302 for validation, 13,210 to fit
VAL_SEED = 0              # same validation set as the Polynomial Regression lesson
PRICE_CAP = 500_000       # prices above $500,000 were recorded as $500,001

# The ladder: each rung adds ONE change to the rung before it. The validation set decides.
LADDER = (
    ("numbers",  dict()),                                              # 8 numeric features, standardized
    ("ocean",    dict(onehot=True)),                                   # + one-hot ocean_proximity
    ("log",      dict(onehot=True, log=True)),                         # + log of the four skewed columns
    ("clip",     dict(onehot=True, log=True, clip=5.0)),               # + clip z to [-5, 5]
    ("degree_2", dict(onehot=True, log=True, clip=5.0, degree=2)),     # + products of pairs
    ("degree_3", dict(onehot=True, log=True, clip=5.0, degree=3)),     # + products of triples
)
NO_CLIP_CHECK = dict(onehot=True, log=True, degree=3)                  # what happens without the clip

GD_STEPS = 1000           # gradient-descent check on the "clip" rung (same loop as earlier lessons)
GD_LR = 0.1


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
