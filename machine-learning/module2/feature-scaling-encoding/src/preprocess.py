"""Preprocessor: learn every statistic from the training table once, then apply the same steps to any table.

    prep = Preprocessor(scale="standard", encode="onehot_drop").fit(table_train)
    x_train = prep.transform(table_train)
    x_test = prep.transform(table_test)      # uses the TRAINING medians, means, stds and categories

Three steps, in this order:
1. fill gaps: each missing number becomes the training median of its column,
2. scale numbers: standard (z = (x - mean) / std) or minmax (z = (x - min) / (max - min)),
3. encode text: ordinal (one integer per category) or one-hot (one 0/1 column per category).
"""
from __future__ import annotations

import pandas as pd
import torch

from .data import CATEGORICAL, NUMERIC

SCALES = ("none", "standard", "minmax")
ENCODINGS = ("none", "ordinal", "onehot", "onehot_drop")


class Preprocessor:
    def __init__(self, scale: str = "standard", encode: str = "onehot_drop", impute: bool = True,
                 order: list[str] | None = None):
        if scale not in SCALES or encode not in ENCODINGS:
            raise ValueError(f"scale in {SCALES}, encode in {ENCODINGS}")
        self.scale, self.encode, self.impute, self.order = scale, encode, impute, order

    @staticmethod
    def _numbers(table: pd.DataFrame) -> torch.Tensor:
        return torch.tensor(table[list(NUMERIC)].to_numpy(), dtype=torch.float64)

    def fit(self, table: pd.DataFrame) -> "Preprocessor":
        x = self._numbers(table)
        self.median = x.nanmedian(0).values                  # 1. per-column median, gaps ignored
        if self.impute:
            x = torch.where(x.isnan(), self.median, x)
        self.mean, self.std = x.mean(0), x.std(0, correction=0)   # 2. same as scikit-learn's StandardScaler
        self.min, self.max = x.min(0).values, x.max(0).values
        self.categories = self.order or sorted(table[CATEGORICAL].unique())   # 3. alphabetical by default
        return self

    def transform(self, table: pd.DataFrame) -> torch.Tensor:
        x = self._numbers(table)
        if self.impute:
            x = torch.where(x.isnan(), self.median, x)
        if self.scale == "standard":
            x = (x - self.mean) / self.std
        elif self.scale == "minmax":
            x = (x - self.min) / (self.max - self.min)
        if self.encode == "none":
            return x
        codes = torch.tensor([self.categories.index(c) for c in table[CATEGORICAL]])
        if self.encode == "ordinal":
            return torch.cat([x, codes.unsqueeze(1).double()], 1)
        onehot = torch.nn.functional.one_hot(codes, len(self.categories)).double()
        if self.encode == "onehot_drop":
            onehot = onehot[:, 1:]                             # drop the first category: the bias covers it
        return torch.cat([x, onehot], 1)

    def feature_names(self) -> list[str]:
        names = list(NUMERIC)
        if self.encode == "ordinal":
            names.append("ocean_code")
        elif self.encode.startswith("onehot"):
            cats = self.categories[1:] if self.encode == "onehot_drop" else self.categories
            names += [f"ocean={c}" for c in cats]
        return names
