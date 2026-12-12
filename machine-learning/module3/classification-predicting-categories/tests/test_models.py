"""The building blocks: labels, the training loop, decision rules, baseline."""
import numpy as np
import torch

from src.data import band_label, binary_label, split_indices
from src.models import (Standardizer, accuracy, confusion, least_squares, majority_class, predict_binary,
                        predict_class, train_scores)


def test_labels_are_categories():
    price = np.array([50_000, 150_000, 200_000, 250_000, 350_000])
    assert binary_label(price, 200_000).tolist() == [0, 0, 0, 1, 1]
    assert band_label(price).tolist() == [0, 1, 2, 2, 3]


def test_split_matches_the_regression_lessons():
    fit, val, test = split_indices(20640)
    assert (len(fit), len(val), len(test)) == (13210, 3302, 4128)
    assert len(set(fit) | set(val) | set(test)) == 20640


def test_loop_matches_least_squares_binary_and_one_hot():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(np.int64)
    z = Standardizer().fit(x).transform(x)
    gd = train_scores(z, torch.tensor(y), torch.device("cpu"), steps=2000, lr=0.1)
    ls = least_squares(z, torch.tensor(y))
    assert gd.out_features == 1 and torch.allclose(gd.weight, ls.weight, atol=1e-6)
    onehot = torch.eye(3, dtype=torch.float64)[torch.tensor(rng.integers(0, 3, 200))]
    assert train_scores(z, onehot, torch.device("cpu"), steps=10, lr=0.1).out_features == 3


def test_decision_rules_and_metrics():
    s = np.array([-0.2, 0.49, 0.51, 1.7])
    assert predict_binary(s).tolist() == [0, 0, 1, 1]
    assert predict_class(np.array([[0.1, 0.9, 0.3], [0.8, 0.1, 0.0]])).tolist() == [1, 0]
    label = np.array([0, 1, 1, 1])
    assert accuracy(predict_binary(s), label) == 0.75
    assert confusion(predict_binary(s), label) == {"tp": 2, "fn": 1, "fp": 0, "tn": 1}
    assert majority_class(label) == 1
