"""Polynomial features. The model stays linear; only its input columns change."""
from __future__ import annotations

from itertools import combinations_with_replacement
from math import comb

import torch


class Standardizer:
    """z = (x - mean) / std, with mean and std learned on the fitting set (previous lesson)."""

    def fit(self, x: torch.Tensor) -> "Standardizer":
        self.mean, self.std = x.mean(0), x.std(0, unbiased=False)
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def poly_features(x: torch.Tensor, degree: int) -> torch.Tensor:
    """One feature, shape (n, 1) -> [x, x², ..., x^degree], shape (n, degree). The bias stays in nn.Linear."""
    return torch.cat([x ** k for k in range(1, degree + 1)], dim=1)


def poly_terms(n_features: int, degree: int) -> list[tuple[int, ...]]:
    """Every product of at most `degree` input columns, e.g. (0,), (1,), (0, 0), (0, 1), (1, 1) for 2 inputs.
    Same order as scikit-learn's PolynomialFeatures (without its column of ones)."""
    return [t for d in range(1, degree + 1) for t in combinations_with_replacement(range(n_features), d)]


def poly_features_multi(x: torch.Tensor, degree: int) -> torch.Tensor:
    """Several features -> all their powers and products up to `degree`."""
    cols = [x[:, list(t)].prod(dim=1, keepdim=True) for t in poly_terms(x.shape[1], degree)]
    return torch.cat(cols, dim=1)


def n_poly_columns(n_features: int, degree: int) -> int:
    """Columns of poly_features_multi plus the bias: C(n + d, d)."""
    return comb(n_features + degree, degree)
