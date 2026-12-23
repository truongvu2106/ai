"""The numbers the video shows: run `python -m src.train` first."""
import json

import numpy as np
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


def test_small_example(r):
    s = r["small"]
    z, t = np.array(s["z"]), 2 * np.array(s["label"]) - 1
    margin = t * (z @ np.array(s["w"]) + s["b"])
    assert len(s["support"]) == 3 and margin.min() > 0.999         # nobody inside the street
    assert np.allclose(margin[s["support"]], 1, atol=1e-3)
    assert max(s["lines_width"]) < s["width"]                      # every other separating line: a narrower street
    assert all(((z @ np.array(ln[:2]) + ln[2] > 0) == (t > 0)).all() for ln in s["lines"])
    assert s["only_sv"]["width"] == pytest.approx(s["width"], abs=1e-5) and s["largest_change_removing_another"] < 1e-4
    assert all(a["width"] > s["width"] for a in s["remove_one_sv"])


def test_the_widest_street_helps_only_a_little_on_average(r):
    t = r["trials"]
    assert t["separable"] > 100 and 0 < t["svm_mean"] - t["lines_mean"] < 0.01 and t["svm_mean"] > t["lines_worst_mean"] + 0.02


def test_c_sets_the_width(r):
    rows = r["soft"]["rows"]
    assert [x["width"] for x in rows] == sorted((x["width"] for x in rows), reverse=True)
    assert [x["n_sv"] for x in rows] == sorted((x["n_sv"] for x in rows), reverse=True)


def test_linear_svm_is_close_to_logistic_regression(r):
    m = r["linear"]
    assert m["primal_agree_val"] > 0.999 and abs(m["val_acc"] - m["logistic_val"]) < 0.01
    assert abs(m["map_val"] - m["map_logistic_val"]) < 0.01


def test_gamma_is_a_complexity_knob(r):
    rows = [x for x in r["map"]["rows"] if x["C"] == 10]
    assert [x["train_acc"] for x in rows] == sorted(x["train_acc"] for x in rows)
    val = [x["val_acc"] for x in rows]
    assert val.index(max(val)) not in (0, len(val) - 1)            # best in the middle: too small underfits, too large overfits


def test_only_the_support_vectors_matter(r):
    o = r["map"]["only_sv"]
    assert o["agree_val"] > 0.998 and o["n"] < 0.4 * r["data"]["n_fit"]


def test_same_as_scikit_learn(r):
    if r["sklearn"] is None:
        pytest.skip("scikit-learn not installed")
    assert r["sklearn"]["agree_val"] > 0.998


def test_test_set(r):
    t = r["test"]
    assert t["map_acc"] > t["all_acc"] > t["linear_acc"] > t["baseline_acc"] and abs(t["map_acc"] - t["knn_acc"]) < 0.01
