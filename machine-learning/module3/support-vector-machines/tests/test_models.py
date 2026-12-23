"""The building blocks: hinge loss, the SMO solver, kernels, and a check against scikit-learn."""
import numpy as np
import pytest
import torch

from src.data import binary_label, split_indices
from src.models import KernelSVM, Standardizer, hinge_loss, perceptron_line, rbf_kernel, train_linear_svm

X = np.array([[0.0, 0.0], [0.0, 2.0], [-3.0, 1.0], [2.0, 0.0], [2.0, 2.0], [5.0, 1.0]])
Y = np.array([0, 0, 0, 1, 1, 1])


def blobs(n=200, seed=0, gap=1.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return rng.normal(size=(n, 2)) + gap * (2 * y[:, None] - 1), y


def test_labels_and_split_match_the_previous_lessons():
    assert binary_label(np.array([150_000, 200_000, 250_000]), 200_000).tolist() == [0, 0, 1]
    fit, val, test = split_indices(20640)
    assert (len(fit), len(val), len(test)) == (13210, 3302, 4128)


def test_hinge_loss():
    score, t = torch.tensor([2.0, 1.0, 0.5, -1.0]), torch.ones(4)
    assert hinge_loss(score, t).tolist() == [0.0, 0.0, 0.5, 2.0]
    assert hinge_loss(-score, -t).tolist() == [0.0, 0.0, 0.5, 2.0]


def test_widest_street_by_hand():
    m = KernelSVM(C=1e5, kernel="linear", tol=1e-8).fit(X, Y)      # classes at x = 0 and x = 2: the middle is x = 1
    assert np.allclose(m.w, [1.0, 0.0], atol=1e-6) and abs(m.b + 1) < 1e-6 and abs(m.street_width - 2) < 1e-6
    assert set(m.support.tolist()) <= {0, 1, 3, 4}                 # never the two far districts


def test_dropping_the_others_changes_nothing():
    x, y = blobs(60, gap=3.0)
    m = KernelSVM(C=1e5, kernel="linear", tol=1e-8).fit(x, y)
    again = KernelSVM(C=1e5, kernel="linear", tol=1e-8).fit(x[m.support], y[m.support])
    assert len(m.support) < 10 and np.allclose(m.w, again.w, atol=1e-5) and abs(m.b - again.b) < 1e-5


def test_no_line_has_a_wider_street():
    x, y = blobs(60, gap=3.0)
    m = KernelSVM(C=1e5, kernel="linear", tol=1e-8).fit(x, y)
    for s in range(20):
        w, b = perceptron_line(x, y, np.random.default_rng(s))
        assert 2 * np.min(np.abs(x @ w + b)) / np.linalg.norm(w) <= m.street_width + 1e-6


def test_the_rules_of_the_dual():
    x, y = blobs()
    m = KernelSVM(C=2.0, gamma=0.5).fit(x, y)
    margin = m.score(x) * torch.tensor(2.0 * y - 1)
    assert m.alpha.min() >= 0 and m.alpha.max() <= 2.0 and abs(float(m.coef.sum())) < 1e-9
    assert (margin[m.alpha == 0] >= 1 - 2e-3).all()                # outside the street: no weight
    assert (margin[m.alpha == 2.0] <= 1 + 2e-3).all()              # inside or wrong: the full price C
    free = (m.alpha > 0) & (m.alpha < 2.0)
    assert (margin[free] - 1).abs().max() < 2e-3                   # exactly on the edge


def test_smaller_c_gives_a_wider_street():
    x, y = blobs()
    width = [KernelSVM(C=c, kernel="linear").fit(x, y).street_width for c in (0.01, 1.0, 100.0)]
    assert width == sorted(width, reverse=True)


def test_hinge_gradient_descent_finds_the_same_line():
    x, y = blobs()
    dual, primal = KernelSVM(C=1.0, kernel="linear", tol=1e-6).fit(x, y), train_linear_svm(torch.tensor(x), y, C=1.0)
    assert np.allclose(dual.w, primal.weight.detach()[0], atol=0.01) and abs(dual.b - primal.bias.item()) < 0.01


def test_kernel_trick_identity():
    rng = np.random.default_rng(0)
    phi = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
    for a, b in rng.normal(size=(20, 2, 2)):
        assert np.isclose((a @ b) ** 2, phi(a) @ phi(b))


def test_rbf_kernel():
    z = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(rbf_kernel(z, z, 2.0), torch.tensor([[1.0, np.exp(-2)], [np.exp(-2), 1.0]], dtype=torch.float64))


@pytest.mark.parametrize("kernel,C,gamma", [("linear", 1.0, 1.0), ("rbf", 1.0, 0.5), ("rbf", 100.0, 2.0)])
def test_same_scores_as_scikit_learn(kernel, C, gamma):
    svm = pytest.importorskip("sklearn.svm")
    x, y = blobs(400, seed=3, gap=0.7)
    q, _ = blobs(100, seed=4)
    ref = svm.SVC(C=C, kernel=kernel, gamma=gamma, tol=1e-6).fit(x, y)
    m = KernelSVM(C=C, kernel=kernel, gamma=gamma, tol=1e-6).fit(x, y)
    assert np.allclose(m.score(q), ref.decision_function(q), atol=1e-3)


def test_standardizer():
    x = np.array([[1.0, 10.0], [3.0, 30.0]])
    assert Standardizer().fit(x).transform(x).tolist() == [[-1.0, -1.0], [1.0, 1.0]]
