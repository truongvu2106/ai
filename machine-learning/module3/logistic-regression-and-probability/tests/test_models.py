"""The building blocks: sigmoid, cross-entropy, the training loop, softmax, calibration."""
import numpy as np
import torch

from src.data import band_label, binary_label, split_indices
from src.models import (Standardizer, accuracy, calibration, confusion, log_loss, logits, predict, sigmoid, softmax,
                        train_logistic, train_softmax)


def test_labels_and_split_match_the_classification_lesson():
    price = np.array([50_000, 150_000, 200_000, 250_000, 350_000])
    assert binary_label(price, 200_000).tolist() == [0, 0, 0, 1, 1]
    assert band_label(price).tolist() == [0, 1, 2, 2, 3]
    fit, val, test = split_indices(20640)
    assert (len(fit), len(val), len(test)) == (13210, 3302, 4128)


def test_sigmoid_and_softmax():
    z = np.array([-50.0, -2.0, 0.0, 2.0, 50.0])
    p = sigmoid(z)
    assert p[2] == 0.5 and np.all((p >= 0) & (p <= 1))
    assert np.allclose(sigmoid(-z), 1 - p)                          # symmetry
    s = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(s.sum(axis=1), 1) and np.allclose(s[1], 1 / 3)
    two = softmax(np.array([[0.0, 1.3]]))[0, 1]
    assert np.isclose(two, sigmoid(1.3))                            # two classes: softmax = sigmoid


def test_log_loss_matches_pytorch():
    rng = np.random.default_rng(0)
    z, y = rng.normal(size=50), rng.integers(0, 2, 50)
    ours = log_loss(sigmoid(z), y)
    ref = torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(z), torch.tensor(y, dtype=torch.float64))
    assert abs(ours - ref.item()) < 1e-12
    assert np.isclose(log_loss(np.full(4, 0.5), np.array([0, 1, 0, 1])), np.log(2))


def test_gradient_is_p_minus_y_times_x():
    rng = np.random.default_rng(1)
    x, y = torch.tensor(rng.normal(size=(30, 2))), torch.tensor(rng.integers(0, 2, 30), dtype=torch.float64)
    w = torch.tensor([0.3, -0.7], dtype=torch.float64, requires_grad=True)
    torch.nn.functional.binary_cross_entropy_with_logits(x @ w, y).backward()
    by_hand = ((torch.sigmoid(x @ w) - y)[:, None] * x).mean(0)
    assert torch.allclose(w.grad, by_hand.detach())


def test_loop_learns_and_matches_sklearn_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    y = (x[:, 0] - 0.5 * x[:, 1] + 0.3 * rng.normal(size=400) > 0).astype(np.int64)
    z = Standardizer().fit(x).transform(x)
    rec = []
    m = train_logistic(z, torch.tensor(y), torch.device("cpu"), steps=500, lr=0.5, record=rec)
    assert rec[0] == np.log(2) or abs(rec[0] - np.log(2)) < 1e-12        # zero weights: p = 0.5 everywhere
    assert rec[-1] < rec[0] and m.weight[0, 0] > 0 > m.weight[0, 1]
    assert accuracy(predict(sigmoid(logits(m, z))), y) > 0.9
    ms = train_softmax(z, torch.tensor(y), 2, torch.device("cpu"), steps=50, lr=0.5)
    assert ms.out_features == 2


def test_metrics_and_calibration():
    p = np.array([0.1, 0.4, 0.6, 0.9])
    label = np.array([0, 1, 1, 1])
    assert predict(p).tolist() == [0, 0, 1, 1] and predict(p, 0.3).tolist() == [0, 1, 1, 1]
    assert confusion(predict(p), label) == {"tp": 2, "fn": 1, "fp": 0, "tn": 1}
    rows, ece = calibration(p, label, bins=2)
    assert [r["n"] for r in rows] == [2, 2] and rows[1]["frac_yes"] == 1.0 and 0 <= ece <= 1
