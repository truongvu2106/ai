"""The pipeline: column counts, no peeking at other tables, one-file save and load."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import NUMERIC
from src.metrics import mae, r2, rmse
from src.pipeline import HousePricePipeline, poly_terms


def table(n=40, seed=0):
    g = np.random.default_rng(seed)
    t = pd.DataFrame({c: g.uniform(1, 10, n) for c in NUMERIC})
    t["ocean"] = g.choice(["<1H OCEAN", "INLAND", "NEAR BAY"], n)
    t.loc[3, "bedrooms"] = np.nan
    return t


def test_metrics_by_hand():
    pred, true = np.array([1.0, 2.0, 5.0]), np.array([1.0, 4.0, 2.0])
    assert mae(pred, true) == pytest.approx(5 / 3)
    assert rmse(pred, true) == pytest.approx(math.sqrt(13 / 3))
    assert r2(np.full(3, true.mean()), true) == pytest.approx(0.0)      # the mean baseline scores 0


def test_column_counts():
    t = table()
    assert len(poly_terms(8, 2)) == 44 and len(poly_terms(8, 3)) == 164
    p = HousePricePipeline(log=True, clip=5.0, degree=3, onehot=True).fit(t, t["income"] * 3)
    assert p.transform(t).shape == (40, 164 + 2)          # 3 categories -> 2 one-hot columns
    assert p.n_parameters() == 167
    assert len(p.feature_names()) == 166


def test_statistics_come_from_the_fitting_table_only():
    a, b = table(seed=1), table(seed=2)
    b[list(NUMERIC)] = b[list(NUMERIC)] * 100                # a very different table
    p = HousePricePipeline(log=True).fit(a, a["income"])
    mean_before = p.mean.clone()
    p.transform(b)                                           # transforming never changes what was learned
    assert torch.equal(p.mean, mean_before)


def test_gap_is_filled_with_training_median():
    t = table()
    p = HousePricePipeline().fit(t, t["income"])
    j = NUMERIC.index("bedrooms")
    assert p.median[j] == pytest.approx(np.nanmedian(t["bedrooms"]))
    assert not torch.isnan(p.transform(t)).any()


def test_clip_bounds_every_column():
    t = table()
    far = t.head(1).copy()
    far["occupancy"] = 1e6
    p = HousePricePipeline(clip=5.0).fit(t, t["income"])
    assert float(p.transform(far).abs().max()) <= 5.0


def test_save_and_load_give_identical_predictions(tmp_path):
    t = table()
    p = HousePricePipeline(log=True, clip=5.0, degree=2, onehot=True).fit(t, t["income"] * 2 + t["rooms"])
    p.save(tmp_path / "pipe.pt")
    q = HousePricePipeline.load(tmp_path / "pipe.pt")       # torch.load(weights_only=True) inside
    assert torch.equal(p.predict(t), q.predict(t))


def test_least_squares_recovers_a_linear_rule():
    t = table(200)
    y = 3 * t["income"] - 2 * t["house_age"] + 7
    p = HousePricePipeline().fit(t.fillna(1.0), y)
    assert np.allclose(p.predict(t.fillna(1.0)).numpy(), y, atol=1e-8)
