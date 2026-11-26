"""Models and losses: one linear model, three ways to measure its miss, and the closed form."""
from __future__ import annotations

import torch
from torch import nn

from .config import HUBER_DELTA

LOSS_NAMES = ("mse", "mae", "huber")


def make_loss(name: str) -> nn.Module:
    """The only line that changes between the three models."""
    if name == "mse":
        return nn.MSELoss()                      # mean of r^2
    if name == "mae":
        return nn.L1Loss()                       # mean of |r|
    if name == "huber":
        return nn.HuberLoss(delta=HUBER_DELTA)   # r^2 / 2 near 0, linear beyond delta
    raise ValueError(f"Unknown loss {name!r}; choose from {LOSS_NAMES}")


class LinearRegression(nn.Module):
    """y_hat = w . z + b on standardized features z = (x - mean) / std (mean, std from the training set)."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)          # n_features weights + 1 bias
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        with torch.no_grad():                           # start from w = 0, b = 0
            self.linear.weight.zero_()
            self.linear.bias.zero_()

    def fit_scaler(self, x_train: torch.Tensor) -> "LinearRegression":
        self.mean = x_train.mean(0)
        self.std = x_train.std(0)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear((x - self.mean) / self.std)

    def raw_weights(self) -> tuple[torch.Tensor, float]:
        """The same model on raw features: y_hat = sum(a_j * x_j) + c."""
        w = self.linear.weight.detach().flatten()
        a = w / self.std
        c = float(self.linear.bias.detach() - (a * self.mean).sum())
        return a, c


def build_model(n_features: int = 8) -> LinearRegression:
    return LinearRegression(n_features)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def least_squares(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Normal equations: add a column of ones, then solve (A^T A) theta = A^T y.
    Returns theta = [w_1, ..., w_d, b]. In float64 for accuracy."""
    a = torch.cat([x.double(), torch.ones(len(x), 1, dtype=torch.float64, device=x.device)], dim=1)
    return torch.linalg.solve(a.T @ a, a.T @ y.double()).flatten()
