"""Models: a mean baseline, Linear Regression on one feature, Multiple Linear Regression on eight."""
from __future__ import annotations

import torch
from torch import nn

MODEL_NAMES = ("baseline_mean", "income_only", "multiple")


class MeanBaseline(nn.Module):
    """Always predicts the average training price."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1))

    def fit(self, y: torch.Tensor) -> "MeanBaseline":
        self.mean = y.mean().reshape(1)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean.expand(x.shape[0], 1)


class LinearRegression(nn.Module):
    """y_hat = w1*z1 + ... + wd*zd + b, where z = (x - mean) / std are standardized features.

    `mean` and `std` are buffers (saved with the model, not learned): they come from the
    training set only, through `fit_scaler`. With standardize=False the model sees raw features.
    """

    def __init__(self, n_features: int, standardize: bool = True):
        super().__init__()
        self.standardize = standardize
        self.linear = nn.Linear(n_features, 1)          # n_features weights + 1 bias
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        with torch.no_grad():                           # start from w = 0, b = 0, like the video
            self.linear.weight.zero_()
            self.linear.bias.zero_()

    def fit_scaler(self, x_train: torch.Tensor) -> "LinearRegression":
        if self.standardize:
            self.mean = x_train.mean(0)
            self.std = x_train.std(0)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear((x - self.mean) / self.std)

    def raw_weights(self) -> tuple[torch.Tensor, float]:
        """The same model written on raw features: y_hat = sum(a_j * x_j) + c."""
        w = self.linear.weight.detach().flatten()
        a = w / self.std
        c = float(self.linear.bias.detach() - (a * self.mean).sum())
        return a, c


def build_model(name: str, n_features: int = 8) -> nn.Module:
    if name == "baseline_mean":
        return MeanBaseline()
    if name == "income_only":
        return LinearRegression(1)
    if name == "multiple":
        return LinearRegression(n_features)
    if name == "multiple_raw":
        return LinearRegression(n_features, standardize=False)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES + ('multiple_raw',)}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
