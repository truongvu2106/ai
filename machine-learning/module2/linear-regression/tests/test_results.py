"""Sanity checks on outputs/results.json before any number goes into the video."""
import json

import pytest

from src.config import RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("Run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split_sizes(r):
    d = r["data"]
    assert d["n_train"] + d["n_test"] == d["n_total"] == 20640


def test_gradient_descent_matches_closed_form(r):
    assert abs(r["model"]["w"] - r["closed_form"]["w"]) < 1e-3
    assert abs(r["model"]["b"] - r["closed_form"]["b"]) < 1e-3


def test_line_beats_baseline(r):
    lin, base = r["metrics"]["linear"], r["metrics"]["baseline"]
    assert lin["mae"] < base["mae"]
    assert 0.4 < lin["r2"] < 0.55
    assert abs(base["r2"]) < 0.01


def test_learned_line_beats_hand_lines(r):
    assert all(h["test_mse"] > r["model"]["test_mse"] for h in r["hand_lines"])


def test_big_learning_rate_explodes(r):
    t = r["training"]
    assert t["lr_big_loss_50"] > 1e6 * t["loss_first"]
    assert t["loss_last"] < t["loss_first"]


def test_failure_cases(r):
    f = r["failure"]
    assert f["mae_capped"] > 2 * f["mae_other"]
    assert f["near_bay_40k"] > 1.5 * f["inland_40k"]
    assert r["predictions"]["income_150k"] > r["data"]["cap_dollars"]
