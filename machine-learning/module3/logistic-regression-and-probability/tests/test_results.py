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


def test_logistic_beats_baselines_and_matches_sklearn(r):
    o = r["one_feature"]
    assert o["val"]["acc"] > r["baseline"]["val"]["acc"] + 0.15
    assert o["val"]["log_loss"] < r["baseline"]["val"]["log_loss"]
    assert o["sklearn_max_diff"] is None or o["sklearn_max_diff"] < 1e-4
    assert 0 < o["val_p_min"] and o["val_p_max"] < 1


def test_odds_reading(r):
    o = r["one_feature"]
    assert abs(o["odds_at"]["5"] / o["odds_at"]["4"] - o["odds_ratio"]) < 1e-9
    assert abs(o["p_at"]["4"] - o["odds_at"]["4"] / (1 + o["odds_at"]["4"])) < 1e-12


def test_probabilities_are_calibrated(r):
    assert r["calibration"]["ece"] < 0.05


def test_cross_entropy_learns_faster_from_a_bad_start(r):
    race = r["race"]
    assert race["bce"]["first_step_above_70"] < race["mse"]["first_step_above_70"] / 3


def test_too_correct_districts_barely_matter(r):
    t = r["too_correct"]
    assert t["share_of_ce"] < 0.01 < t["share_of_mse"]
    assert abs(t["without"]["cut_income"] - r["one_feature"]["cut_income"]) < 0.05


def test_softmax_unmasks_the_bands(r):
    b = r["bands"]
    assert min(b["pred_val"]) > 0 and 0 in b["mse_pred_val"] and b["acc"] > b["mse_acc"]


def test_threshold_is_a_choice(r):
    rare = r["rare"]
    assert rare["cut_low"]["tp"] > rare["cut_05"]["tp"] and rare["cut_low"]["fp"] > rare["cut_05"]["fp"]
