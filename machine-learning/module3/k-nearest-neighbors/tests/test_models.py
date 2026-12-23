"""The building blocks: scaling, neighbor search, votes, and a check against scikit-learn."""
import numpy as np
import pytest
import torch

from src.data import binary_label, split_indices
from src.models import KNNClassifier, Standardizer, vote_shares

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [5.0, 5.0], [6.0, 5.0]])
Y = np.array([0, 1, 1, 0, 0])


def test_labels_and_split_match_the_previous_lessons():
    assert binary_label(np.array([150_000, 200_000, 250_000]), 200_000).tolist() == [0, 0, 1]
    fit, val, test = split_indices(20640)
    assert (len(fit), len(val), len(test)) == (13210, 3302, 4128)


def test_neighbors_are_sorted_and_correct():
    dist, idx = KNNClassifier(3).fit(X, Y).neighbors([[0.0, 0.0]])
    assert idx.tolist() == [[0, 1, 2]]
    assert torch.allclose(dist, torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float64))
    dist, _ = KNNClassifier(1, p=1).fit(X, Y).neighbors([[3.0, 3.0]])
    assert dist.item() == 4.0                                      # Manhattan: |5 − 3| + |5 − 3|


def test_the_vote_changes_with_k():
    q = [[0.1, 0.1]]
    assert KNNClassifier(1).fit(X, Y).predict(q).tolist() == [0]
    assert KNNClassifier(3).fit(X, Y).predict(q).tolist() == [1]
    assert KNNClassifier(5).fit(X, Y).predict(q).tolist() == [0]   # k = n: always the majority class


def test_k1_memorises_distinct_points():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 3)), rng.integers(0, 2, 200)
    assert (KNNClassifier(1).fit(x, y).predict(x) == y).all()


def test_distance_weights():
    knn = KNNClassifier(3, weights="distance").fit(X, Y)
    assert knn.predict_proba([[0.0, 0.0]]).tolist() == [0.0]       # an exact match decides alone
    p = knn.predict_proba([[0.5, 0.0]])[0]                         # weights 2, 2, 1/sqrt(4.25); classes 0, 1, 1
    w = 1 / np.sqrt(4.25)
    assert abs(p - (2 + w) / (4 + w)) < 1e-12


def test_vote_shares_equal_separate_runs():
    rng = np.random.default_rng(1)
    x, y, q = rng.normal(size=(300, 2)), rng.integers(0, 2, 300), rng.normal(size=(50, 2))
    knn = KNNClassifier().fit(x, y)
    shares = vote_shares(knn.y[knn.neighbors(q, k=51)[1]], (1, 5, 51))
    for k, s in shares.items():
        assert np.allclose(s, KNNClassifier(k).fit(x, y).predict_proba(q))


def test_units_change_the_neighbors_and_standardization_undoes_it():
    rng = np.random.default_rng(2)
    x, y, q = rng.normal(size=(300, 2)), rng.integers(0, 2, 300), rng.normal(size=(50, 2))
    dollars = np.array([10_000.0, 1.0])
    near = lambda a, b: KNNClassifier(5).fit(a, y).neighbors(b)[1]
    assert not torch.equal(near(x, q), near(x * dollars, q * dollars))
    s1, s2 = Standardizer().fit(x), Standardizer().fit(x * dollars)
    assert torch.equal(near(s1.transform(x), s1.transform(q)), near(s2.transform(x * dollars), s2.transform(q * dollars)))


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_same_answers_as_scikit_learn(p, weights):
    sk = pytest.importorskip("sklearn.neighbors")
    rng = np.random.default_rng(3)
    x, q = rng.normal(size=(500, 4)), rng.normal(size=(100, 4))
    y = (x[:, 0] + x[:, 1] ** 2 > 0.5).astype(np.int64)
    ref = sk.KNeighborsClassifier(n_neighbors=7, p=p, weights=weights).fit(x, y)
    assert np.allclose(KNNClassifier(7, p=p, weights=weights).fit(x, y).predict_proba(q), ref.predict_proba(q)[:, 1])
