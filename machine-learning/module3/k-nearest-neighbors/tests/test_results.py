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


def test_neighbors_on_the_map_beat_a_line_and_a_tree(r):
    m = r["map"]
    assert m["best"]["val_acc"] > r["tree_lesson"]["map_val_12_levels"] > m["logistic_val"]


def test_the_example_vote_flips(r):
    v = r["query"]["votes"]
    assert r["query"]["label"] == 1 and v["1"] == 0 and v["5"] == 3 and v["15"] > 7


def test_k_is_a_complexity_knob(r):
    for rows in (r["map"]["sweep"], r["k_sweep"]):
        train = [x["train_acc"] for x in rows]
        assert train == sorted(train, reverse=True)                # larger k = smoother = lower training accuracy
        best = max(x["val_acc"] for x in rows)
        assert best > rows[0]["val_acc"] and best > rows[-1]["val_acc"] + 0.05
    assert r["k_sweep"][0]["train_acc"] == 1.0


def test_units_matter(r):
    s = r["scale"]
    assert s["standardized"]["best"]["val_acc"] > s["raw"]["best"]["val_acc"] > s["dollars"]["best"]["val_acc"]
    assert s["distance_share"]["raw"][1] > 0.9 and s["distance_share"]["dollars"][0] > 0.999
    assert s["example"]["raw_nearest"]["km"] > 100 > 10 > s["example"]["std_nearest"]["km"]


def test_more_features_can_hurt(r):
    s = r["subsets"]
    assert s["latitude + longitude"]["val_acc"] > s["all four"]["val_acc"] + 0.03


def test_noise_hurts_knn_not_logistic(r):
    first, last = r["noise"][0], r["noise"][-1]
    assert first["knn_best"]["val_acc"] - last["knn_best"]["val_acc"] > 0.1
    assert abs(first["logistic_val"] - last["logistic_val"]) < 0.01
    ratio = [c["near_over_far"] for c in r["contrast"]]
    assert ratio == sorted(ratio)


def test_same_as_scikit_learn(r):
    if r["sklearn"] is None:
        pytest.skip("scikit-learn not installed")
    assert r["sklearn"]["agree_val"] == 1.0


def test_no_neighbors_no_answer(r):
    acc = [h["acc"] for h in r["hidden_region"]]
    assert acc == sorted(acc, reverse=True) and acc[0] - acc[-1] > 0.2


def test_test_set(r):
    t = r["test"]
    assert t["location_acc"] > t["tree_acc"] > t["all_four_acc"] > t["logistic_acc"] > t["baseline_acc"]
