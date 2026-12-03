"""One linear model: y_hat = w . features + b. Trained by gradient descent or solved by least squares."""
from __future__ import annotations

import torch
from torch import nn


class LinearRegression(nn.Module):
    """The same nn.Linear as in every regression lesson. Polynomial regression only changes its input."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 1, dtype=torch.float64)
        with torch.no_grad():                    # start from w = 0, b = 0
            self.linear.weight.zero_()
            self.linear.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def build_model(n_features: int) -> LinearRegression:
    return LinearRegression(n_features)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def design(x: torch.Tensor) -> torch.Tensor:
    """Add the column of ones that carries the bias."""
    x = x.double().cpu()
    return torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], 1)


def least_squares(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """theta = [w_1, ..., w_d, b] minimizing the MSE (an SVD-based solver copes with nearly parallel columns)."""
    return torch.linalg.lstsq(design(x), y.double().cpu().reshape(-1, 1), driver="gelsd").solution.flatten()


def predict(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (design(x) @ theta).unsqueeze(1)


def to_model(theta: torch.Tensor) -> LinearRegression:
    """Put a least-squares solution into the nn.Linear model, to save it like any other model."""
    m = build_model(len(theta) - 1)
    with torch.no_grad():
        m.linear.weight.copy_(theta[:-1].reshape(1, -1))
        m.linear.bias.copy_(theta[-1:])
    return m


def hessian(x: torch.Tensor) -> torch.Tensor:
    """Hessian of the MSE in (w, b): 2 A^T A / n. Its eigenvalues set how fast gradient descent can go."""
    a = design(x)
    return 2.0 * a.T @ a / len(a)
