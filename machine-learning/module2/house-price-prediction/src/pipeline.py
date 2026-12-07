"""The whole recipe in one object: learn every statistic from the training table, then apply the same steps
to any table, and save it all to ONE file.

    pipe = HousePricePipeline(log=True, clip=5.0, degree=3, onehot=True).fit(table_train, y_train)
    pipe.predict(table_test)                       # dollars
    pipe.save("outputs/models/house_price_pipeline.pt")
    HousePricePipeline.load("outputs/models/house_price_pipeline.pt").predict(new_table)

Steps, in this order (each one only uses numbers learned on the training table):
1. fill gaps     each missing number -> the training median of its column
2. log           the four skewed columns -> log(x)
3. standardize   z = (x - mean) / std
4. clip          z -> [-clip, clip], so no district is further out than the training data allows
5. polynomial    all products of up to `degree` numeric columns (Polynomial Regression lesson)
6. one-hot       ocean_proximity -> 0/1 columns, first category dropped (the bias covers it)
7. nn.Linear     y_hat = w . features + b, solved by least squares (or trained by gradient descent)
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import pandas as pd
import torch
from torch import nn

from .data import CATEGORICAL, NUMERIC, SKEWED


def poly_terms(n_features: int, degree: int) -> list[tuple[int, ...]]:
    """Every product of at most `degree` columns, in scikit-learn's PolynomialFeatures order."""
    return [t for d in range(1, degree + 1) for t in combinations_with_replacement(range(n_features), d)]


class HousePricePipeline:
    def __init__(self, log: bool = False, clip: float | None = None, degree: int = 1, onehot: bool = False):
        self.log, self.clip, self.degree, self.onehot = log, clip, degree, onehot
        self.model: nn.Linear | None = None

    # ---- preprocessing -------------------------------------------------------------------------
    def _numbers(self, table: pd.DataFrame) -> torch.Tensor:
        x = torch.tensor(table[list(NUMERIC)].to_numpy(dtype=float), dtype=torch.float64)
        x = torch.where(x.isnan(), self.median, x)                       # 1. fill gaps
        if self.log:
            j = [NUMERIC.index(c) for c in SKEWED]
            x[:, j] = x[:, j].log()                                      # 2. log
        return x

    def fit_preprocessing(self, table: pd.DataFrame) -> "HousePricePipeline":
        raw = torch.tensor(table[list(NUMERIC)].to_numpy(dtype=float), dtype=torch.float64)
        self.median = raw.nanmedian(0).values
        x = self._numbers(table)
        self.mean, self.std = x.mean(0), x.std(0, correction=0)
        self.categories = sorted(table[CATEGORICAL].unique())
        return self

    def transform(self, table: pd.DataFrame) -> torch.Tensor:
        z = (self._numbers(table) - self.mean) / self.std                # 3. standardize
        if self.clip is not None:
            z = z.clamp(-self.clip, self.clip)                           # 4. clip
        if self.degree > 1:                                              # 5. polynomial terms
            z = torch.cat([z[:, list(t)].prod(1, keepdim=True) for t in poly_terms(z.shape[1], self.degree)], 1)
        if self.onehot:                                                  # 6. one-hot, drop the first
            codes = torch.tensor([self.categories.index(c) for c in table[CATEGORICAL]])
            z = torch.cat([z, nn.functional.one_hot(codes, len(self.categories))[:, 1:].double()], 1)
        return z

    def feature_names(self) -> list[str]:
        names = ["*".join(NUMERIC[i] for i in t) for t in poly_terms(len(NUMERIC), self.degree)]
        if self.onehot:
            names += [f"ocean={c}" for c in self.categories[1:]]
        return names

    # ---- model ---------------------------------------------------------------------------------
    def fit(self, table: pd.DataFrame, y) -> "HousePricePipeline":
        """Learn the preprocessing, then solve least squares for the nn.Linear weights."""
        self.fit_preprocessing(table)
        x = self.transform(table)
        a = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], 1)
        theta = torch.linalg.lstsq(a, torch.as_tensor(y, dtype=torch.float64).reshape(-1, 1), driver="gelsd").solution
        self.model = nn.Linear(x.shape[1], 1, dtype=torch.float64)
        with torch.no_grad():
            self.model.weight.copy_(theta[:-1].T)
            self.model.bias.copy_(theta[-1])
        return self

    def predict(self, table: pd.DataFrame) -> torch.Tensor:
        """Raw table in, dollars out."""
        self.model.eval()
        with torch.no_grad():
            return self.model(self.transform(table)).flatten()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    # ---- one file ------------------------------------------------------------------------------
    def save(self, path) -> None:
        """Settings + every learned statistic + the weights. Only tensors, numbers and strings,
        so it loads with torch.load(..., weights_only=True)."""
        checkpoint = {
            "settings": {"log": self.log, "clip": self.clip, "degree": self.degree, "onehot": self.onehot},
            "median": self.median, "mean": self.mean, "std": self.std, "categories": self.categories,
            "numeric": list(NUMERIC), "skewed": list(SKEWED),
            "state_dict": self.model.state_dict(),
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path) -> "HousePricePipeline":
        ck = torch.load(path, weights_only=True)
        assert ck["numeric"] == list(NUMERIC) and ck["skewed"] == list(SKEWED), "column order changed"
        pipe = cls(**ck["settings"])
        pipe.median, pipe.mean, pipe.std, pipe.categories = ck["median"], ck["mean"], ck["std"], ck["categories"]
        w = ck["state_dict"]["weight"]
        pipe.model = nn.Linear(w.shape[1], 1, dtype=torch.float64)
        pipe.model.load_state_dict(ck["state_dict"])
        return pipe


def baseline(y_train) -> float:
    """The simplest possible model: always predict the training mean."""
    return float(torch.as_tensor(y_train, dtype=torch.float64).mean())
