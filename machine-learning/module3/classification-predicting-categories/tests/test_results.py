"""The numbers the video shows: run `python -m src.train` first."""
import json

import pytest

from src.config import RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split_and_balance(r):
    d = r["data"]
    assert (d["n_fit"], d["n_val"], d["n_test"]) == (13210, 3302, 4128)
    assert 0.35 < d["pos_share_fit"] < 0.5


def test_models_beat_the_majority_baseline(r):
    base = r["baseline"]["val"]["acc"]
    assert base < r["one_feature"]["val"]["acc"] < r["two_features"]["val"]["acc"]
    assert r["test"]["final"]["acc"] > r["test"]["baseline"]["acc"] + 0.1
    assert r["one_feature"]["gd_vs_lstsq_max_diff"] < 1e-8


def test_scores_leave_zero_one(r):
    o = r["one_feature"]
    assert o["score_at"]["15"] > 1.5 and o["val_above_1"] > 0 and o["val_below_0"] > 0


def test_too_correct_districts_hurt(r):
    t = r["too_correct"]
    assert t["n"] > 0 and t["without"]["cut_income"] < r["one_feature"]["cut_income"]
    assert t["without"]["val"]["acc"] > r["one_feature"]["val"]["acc"]


def test_rare_question_accuracy_trap(r):
    rare = r["rare"]
    assert rare["always_no"]["acc"] > 0.9
    assert rare["model"]["tp"] < 0.3 * rare["pos_val"]


def test_masking(r):
    b = r["bands"]
    assert 0 in b["pred_val"] and all(t > 0 for t in b["true_val"])


def test_accuracy_is_a_staircase(r):
    s = r["staircase"]
    assert s["distinct_acc"] <= s["n"] + 1 and s["flat_share"] > 0.9
