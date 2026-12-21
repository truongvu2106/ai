"""The numbers the video shows: run `python -m src.train` first."""
import json

import pytest

from src.config import RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split(r):
    d = r["data"]
    assert (d["n_fit"], d["n_val"], d["n_test"]) == (13210, 3302, 4128)


def test_root_question_is_income(r):
    root = r["root"]
    assert root["feature"] == "income" and abs(root["threshold"] - 4.12) < 0.01
    assert root["gini_children"] == min(f["children_gini"] for f in root["per_feature"])


def test_accuracy_is_blind_to_a_useful_split(r):
    b = r["blind_split"]
    assert abs(b["misclassification"]["gain"]) < 1e-9 < b["gini"]["gain"]
    assert r["criteria"]["gini"]["10"] > r["criteria"]["misclassification"]["10"] + 0.03


def test_same_top_as_scikit_learn(r):
    s = r["sklearn"]
    if s is None:
        pytest.skip("scikit-learn not installed")
    assert s["root_same"] and all(s["depth"][d]["agree_val"] == 1.0 for d in ("1", "2", "3", "4", "6"))


def test_full_tree_memorises(r):
    f = r["full"]
    assert f["train_acc"] == 1.0 and f["val_acc"] < 0.87 and f["leaves_one"] > 300


def test_boxes_beat_a_line_on_location(r):
    assert r["map"]["full_val"] > r["map"]["logistic_val"] + 0.1


def test_controls_help(r):
    c = r["controls"]
    assert c["best_min_leaf"]["val_acc"] > r["full"]["val_acc"]
    assert c["pruning"] is None or c["pruning"]["best"]["leaves"] < c["best_min_leaf"]["leaves"]


def test_tree_is_unstable(r):
    assert max(s["disagree_full"] for s in r["shake"]["runs"]) > 0.05


def test_test_set(r):
    t = r["test"]
    assert t["tree_acc"] > t["logistic_acc"] > t["baseline_acc"]
