"""The building blocks: impurity, the split search, the tree, and a check against scikit-learn."""
import numpy as np
import pytest
import torch

from src.data import binary_label, split_indices
from src.models import DecisionTree, best_split, entropy, gini, misclassification, split_scores


def test_labels_and_split_match_the_previous_lessons():
    assert binary_label(np.array([150_000, 200_000, 250_000]), 200_000).tolist() == [0, 0, 1]
    fit, val, test = split_indices(20640)
    assert (len(fit), len(val), len(test)) == (13210, 3302, 4128)


def test_impurity_values():
    c = torch.tensor([[10.0, 0.0], [5.0, 5.0], [58.0, 42.0]], dtype=torch.float64)
    assert torch.allclose(gini(c), torch.tensor([0.0, 0.5, 2 * 0.58 * 0.42], dtype=torch.float64))
    assert torch.allclose(entropy(c)[:2], torch.tensor([0.0, 1.0], dtype=torch.float64))
    assert torch.allclose(misclassification(c), torch.tensor([0.0, 0.5, 0.42], dtype=torch.float64))


def test_split_search_finds_the_obvious_cut():
    x = torch.tensor([[1.0, 5.0], [2.0, 3.0], [3.0, 9.0], [10.0, 1.0], [11.0, 7.0], [12.0, 2.0]], dtype=torch.float64)
    y = torch.nn.functional.one_hot(torch.tensor([0, 0, 0, 1, 1, 1]), 2).to(torch.float64)
    s = best_split(x, y)
    assert (s.feature, s.threshold, s.n_left, s.n_right) == (0, 6.5, 3, 3) and s.impurity == 0.0
    assert abs(s.gain - 0.5) < 1e-12
    g, thr, _ = split_scores(x, y, min_leaf=4)            # no split leaves 4 on each side of 6 points
    assert torch.isinf(g).all()


def test_misclassification_is_blind_where_gini_is_not():
    # parent 30% yes; children 10% and 45% yes: both still say "no"
    left = torch.tensor([90.0, 10.0], dtype=torch.float64)
    right = torch.tensor([55.0, 45.0], dtype=torch.float64)
    parent = left + right
    for h, blind in ((misclassification, True), (gini, False)):
        gain = h(parent) - (h(left) + h(right)) / 2
        assert (abs(gain) < 1e-12) == blind


def test_tree_memorises_and_depth_cut_equals_max_depth():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = ((x[:, 0] > 0) ^ (x[:, 1] > 0.5)).astype(np.int64)
    full = DecisionTree().fit(x, y)
    assert (full.predict(x) == y).all()                    # grown until pure
    for d in (1, 2, 3):
        small = DecisionTree(max_depth=d).fit(x, y)
        assert (small.predict(x) == full.predict(x, d)).all() and small.n_leaves() == full.n_leaves(d)
    leafy = DecisionTree(min_samples_leaf=20).fit(x, y)
    sizes = [c.sum() for c, f in zip(leafy.counts, leafy.feature) if f < 0]
    assert min(sizes) >= 20
    rules = full.rules(("a", "b", "c"), max_depth=2)
    assert sum(r["n"] for r in rules) == 300 and all(len(r["if"]) <= 2 for r in rules)


def test_same_tree_as_scikit_learn():
    sk_tree = pytest.importorskip("sklearn.tree")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 4))
    y = (x[:, 0] + 0.5 * x[:, 2] ** 2 + 0.3 * rng.normal(size=500) > 0.5).astype(np.int64)
    for d in (1, 2, 4):
        ours = DecisionTree(max_depth=d).fit(x, y)
        sk = sk_tree.DecisionTreeClassifier(max_depth=d, random_state=0).fit(x, y)
        assert ours.feature[0] == sk.tree_.feature[0] and abs(ours.threshold[0] - sk.tree_.threshold[0]) < 1e-6
        assert (ours.predict(x) == sk.predict(x)).all()
