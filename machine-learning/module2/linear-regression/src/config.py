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
TEST_FRACTION = 0.2
BATCH_SIZE = None        # None = full batch: every step uses all training districts
EPOCHS = 3000            # with full batch, one epoch = one gradient step
LR = 0.01                # learning rate used in the lesson
LR_TOO_BIG = 0.08        # the "step too long" experiment: the loss explodes
LR_BIG_EPOCHS = 50

# Units chosen so that the numbers stay small: x in $10,000, y in $100,000.
INCOME_UNIT = 10_000
PRICE_UNIT = 100_000
PRICE_CAP = 500_001      # the dataset caps every higher price at this value

# Steps at which the video shows the line while it learns.
SNAPSHOTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3000)


def set_seed(seed: int = SEED) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(verbose: bool = False) -> torch.device:
    """Use an NVIDIA GPU (CUDA) when PyTorch can see one, otherwise the CPU.

    This lesson trains in about one second on a CPU, so a GPU is optional.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            print(f"Using GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
    else:
        device = torch.device("cpu")
        if verbose:
            print("CUDA not available, using CPU")
    return device
