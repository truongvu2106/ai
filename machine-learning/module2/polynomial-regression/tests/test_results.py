"""The numbers the video shows: run `python -m src.train` first."""
import json

import pytest

from src.config import MAX_DEGREE, RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split(r):
    d = r["data"]
    assert (d["n_fit"], d["n_val"], d["n_test"]) == (13210, 3302, 4128)
    assert d["n_fit"] + d["n_val"] == 16512                 # the training set of the previous lessons


def test_training_error_never_rises_with_degree(r):
    fit = [s["fit_rmse"] for s in r["sweep"]]
    assert all(b <= a + 1e-6 for a, b in zip(fit, fit[1:]))


def test_curve_beats_line(r):
    assert r["line"]["val_r2"] < 0.05
    assert r["chosen"]["val_r2"] > 3 * r["line"]["val_r2"]
    assert r["chosen"]["test_rmse"] < r["line"]["test_rmse"]
    assert 0 < r["best_degree"] <= MAX_DEGREE


def test_peaks_near_los_angeles_and_bay_area(r):
    peaks = r["chosen"]["peaks"]
    assert any(33.5 < p < 34.5 for p in peaks) and any(37.0 < p < 38.0 for p in peaks)


def test_scaling_before_powers(r):
    c = r["conditioning"]
    assert c["corr_raw"] > 0.999 > 0.6 > c["corr_standard"]
    assert c["table"][1]["raw"] > 1e10 and c["table"][2]["raw"] is None   # degree 3 raw: numerically singular
    assert c["table"][2]["standard"] < 100


def test_gd_needs_more_steps_for_more_powers(r):
    steps = [g["steps"] for g in r["gd"]]
    assert steps[2] < steps[3] < steps[4] and steps[-1] is None


def test_small_sample_overfits(r):
    s = r["small"]
    fit = {x["degree"]: x for x in s["sweep"]}
    assert fit[s["high"]]["fit_rmse"] < fit[s["low"]]["fit_rmse"]
    assert fit[s["high"]]["val_rmse"] > 10 * fit[s["low"]]["val_rmse"]
    assert s["high_worse_than_low"] >= 0.95 * s["repeats"]


def test_more_data_more_degree(r):
    best = [x["median_best_degree"] for x in r["sizes"]]
    assert best == sorted(best) and best[0] < best[-1]


def test_multi_feature_extrapolation(r):
    m = r["multi"]
    assert [x["columns"] for x in m] == [9, 45, 165, 495]
    assert all(b["fit_rmse"] < a["fit_rmse"] for a, b in zip(m, m[1:]))
    assert m[1]["val_median_abs_error"] < m[0]["val_median_abs_error"]
    assert m[1]["val_rmse"] > 3 * m[0]["val_rmse"]                     # one district breaks it
    assert m[1]["worst"]["occupancy"] > 2 * r["multi_fit_ranges"]["occupancy_max"]
    assert m[1]["val_rmse_without_worst"] < m[0]["val_rmse_without_worst"]


def test_sklearn_agrees(r):
    if r["sklearn"] is None:
        pytest.skip("scikit-learn not installed")
    assert r["sklearn"]["max_pred_diff_usd"] < 1e-2
    assert r["sklearn"]["multi_columns_match"]
