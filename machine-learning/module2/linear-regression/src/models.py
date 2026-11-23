"""Models: a mean baseline, Linear Regression, and Linear Regression without bias (challenge)."""
from __future__ import annotations

import torch
from torch import nn

MODEL_NAMES = ("baseline_mean", "linear", "linear_no_bias")


class MeanBaseline(nn.Module):
    """Always predicts the average training price, whatever the income."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1))

    def fit(self, y: torch.Tensor) -> "MeanBaseline":
        self.mean = y.mean().reshape(1)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean.expand(x.shape[0], 1)


def build_model(name: str) -> nn.Module:
    """`linear`: y_hat = w * x + b with w = b = 0 at the start, like in the video."""
    if name == "baseline_mean":
        return MeanBaseline()
    if name in ("linear", "linear_no_bias"):
        model = nn.Linear(1, 1, bias=(name == "linear"))
        with torch.no_grad():
            model.weight.zero_()
            if model.bias is not None:
                model.bias.zero_()
        return model
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
