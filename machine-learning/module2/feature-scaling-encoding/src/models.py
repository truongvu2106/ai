"""One linear model, trained by gradient descent or solved in closed form."""
from __future__ import annotations

import torch
from torch import nn


class LinearRegression(nn.Module):
    """y_hat = w . x + b. The features arrive already preprocessed: the model itself never changes."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)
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
    return torch.cat([x.double(), torch.ones(len(x), 1, dtype=torch.float64, device=x.device)], 1)


def least_squares(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """theta = [w_1, ..., w_d, b] minimizing the MSE. lstsq also copes with redundant columns."""
    return torch.linalg.lstsq(design(x).cpu(), y.double().reshape(-1, 1).cpu(), driver="gelsd").solution.flatten()


def predict(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return design(x).cpu() @ theta


def hessian(x: torch.Tensor) -> torch.Tensor:
    """Hessian of the MSE in (w, b): 2 A^T A / n. Its eigenvalues set how fast gradient descent can go."""
    a = design(x)
    return 2.0 * a.T @ a / len(a)
