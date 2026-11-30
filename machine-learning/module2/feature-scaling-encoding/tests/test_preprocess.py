"""The Preprocessor: gaps filled with training medians, scaling, encodings, no peeking at the test set."""
import math

import pandas as pd
import pytest
import torch

from src.data import NUMERIC
from src.models import build_model, count_parameters, design, least_squares, predict
from src.preprocess import Preprocessor


def toy(n=6):
    rows = []
    for i in range(n):
        r = {c: float(i + 1) * (k + 1) for k, c in enumerate(NUMERIC)}
        r["ocean"] = ["INLAND", "NEAR BAY", "<1H OCEAN"][i % 3]
        rows.append(r)
    t = pd.DataFrame(rows)
    t.loc[0, "bedrooms"] = float("nan")
    return t


def test_gap_is_filled_with_training_median():
    t = toy()
    p = Preprocessor(scale="none", encode="none").fit(t)
    x = p.transform(t)
    assert not torch.isnan(x).any()
    assert x[0, NUMERIC.index("bedrooms")] == pytest.approx(t["bedrooms"].median())


def test_without_imputation_nan_survives():
    t = toy()
    x = Preprocessor(scale="none", encode="none", impute=False).fit(t).transform(t)
    assert torch.isnan(x).any()


def test_standard_and_minmax_on_training_data():
    t = toy()
    z = Preprocessor(scale="standard", encode="none").fit(t).transform(t)
    assert torch.allclose(z.mean(0), torch.zeros(8, dtype=z.dtype), atol=1e-12)
    assert torch.allclose(z.std(0, correction=0), torch.ones(8, dtype=z.dtype))
    m = Preprocessor(scale="minmax", encode="none").fit(t).transform(t)
    assert float(m.min()) == 0.0 and float(m.max()) == 1.0


def test_test_rows_use_training_statistics():
    t = toy()
    p = Preprocessor(scale="standard", encode="none").fit(t.iloc[:4])
    z = p.transform(t.iloc[4:])
    expected = (t.iloc[4:][list(NUMERIC)].to_numpy() - p.mean.numpy()) / p.std.numpy()
    assert torch.allclose(z, torch.tensor(expected))


def test_encodings_shapes_and_values():
    t = toy()
    p_all = Preprocessor(encode="onehot").fit(t)
    p_drop = Preprocessor(encode="onehot_drop").fit(t)
    p_ord = Preprocessor(encode="ordinal").fit(t)
    assert p_all.categories == ["<1H OCEAN", "INLAND", "NEAR BAY"]
    x_all, x_drop, x_ord = p_all.transform(t), p_drop.transform(t), p_ord.transform(t)
    assert x_all.shape == (6, 11) and x_drop.shape == (6, 10) and x_ord.shape == (6, 9)
    assert torch.all(x_all[:, 8:].sum(1) == 1)          # exactly one 1 per row
    assert x_ord[1, 8] == 2.0                           # NEAR BAY is the third name alphabetically


def test_dummy_trap_all_columns_plus_bias_is_rank_deficient():
    t = toy(9)
    a_all = design(Preprocessor(encode="onehot").fit(t).transform(t))
    a_drop = design(Preprocessor(encode="onehot_drop").fit(t).transform(t))
    # the category columns add up to the column of ones
    assert torch.allclose(a_all[:, 8:11].sum(1), a_all[:, -1])
    assert torch.linalg.matrix_rank(a_all[:, 8:]) == 3           # 3 category columns + ones: only 3 independent
    assert torch.linalg.matrix_rank(a_drop[:, 8:]) == 3


def test_scaling_does_not_change_least_squares_predictions():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 3, generator=g, dtype=torch.float64) * torch.tensor([1.0, 100.0, 0.01], dtype=torch.float64)
    y = x @ torch.tensor([1.0, 0.02, 30.0], dtype=torch.float64) + 0.1 * torch.randn(50, generator=g, dtype=torch.float64)
    z = (x - x.mean(0)) / x.std(0)
    assert torch.allclose(predict(least_squares(x, y), x), predict(least_squares(z, y), z), atol=1e-8)


def test_model_parameter_count():
    assert count_parameters(build_model(12)) == 13
    assert math.isclose(float(build_model(3)(torch.ones(1, 3)).item()), 0.0)
