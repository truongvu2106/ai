"""Sanity checks on outputs/results.json before any number goes into the video."""
import json

import pytest

from src.config import RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("Run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split(r):
    assert r["data"]["n_train"] == 16512 and r["data"]["n_test"] == 4128


def test_mean_and_median(r):
    c = r["constant"]
    assert abs(c["resid_sum_mean"]) < 1.0                  # residuals around the mean cancel out
    assert abs(c["argmin_mse"] - c["mean"]) < 1_000        # grid step is $1,000
    assert abs(c["argmin_mae"] - c["median"]) < 1_000
    assert c["mean"] > c["median"] + 20_000                # prices are skewed right


def test_each_loss_wins_on_its_own_metric(r):
    m = r["metrics"]
    assert m["mae_clean"]["mae"] < m["mse_clean"]["mae"]
    assert m["mse_clean"]["rmse"] < m["mae_clean"]["rmse"]


def test_typos_move_mse_but_not_mae(r):
    ln, m = r["lines"], r["metrics"]
    move = {k: abs(ln[f"{k}_typos"]["slope"] - ln[f"{k}_clean"]["slope"]) for k in ("mse", "mae", "huber")}
    assert move["mse"] > 10 * move["mae"]
    assert move["mse"] > 5 * move["huber"]
    assert m["mse_typos"]["mae"] - m["mse_clean"]["mae"] > 3_000
    assert abs(m["mae_typos"]["mae"] - m["mae_clean"]["mae"]) < 500


def test_closed_form_matches_gradient_descent(r):
    ls = r["least_squares"]
    assert ls["max_abs_w_diff"] < 1e-4
    assert abs(ls["gd"]["train_mse"] - ls["closed_form"]["train_mse"]) < 1e-4
    assert ls["orth_max"] < 1e-8
    assert ls["closed_form"]["seconds"] < ls["gd"]["seconds"]


def test_copied_feature_makes_the_system_singular(r):
    s = r["singular"]
    assert s["rank_dup"] == s["n_cols_dup"] - 1
    assert s["cond_dup"] > 1e6 * s["cond_ok"]
