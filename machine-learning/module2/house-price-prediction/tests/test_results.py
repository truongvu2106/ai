"""The numbers the video shows: run `python -m src.train` first."""
import json

import pytest

from src.config import LADDER, PIPELINE_PATH, RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split(r):
    d = r["data"]
    assert (d["n_fit"], d["n_val"], d["n_test"], d["n"]) == (13210, 3302, 4128, 20640)
    assert d["missing_bedrooms"] == 207 and d["capped_price"] == 965


def test_baseline_scores_zero_r2(r):
    assert abs(r["baseline"]["val_mean"]["r2"]) < 0.01
    assert r["baseline"]["val_median"]["mae"] < r["baseline"]["val_mean"]["mae"]     # median wins on MAE
    assert r["baseline"]["val_median"]["rmse"] > r["baseline"]["val_mean"]["rmse"]   # mean wins on RMSE


def test_every_rung_beats_the_baseline_and_the_last_rung_wins(r):
    vals = [rung["val"]["rmse"] for rung in r["ladder"]]
    assert [rung["name"] for rung in r["ladder"]] == [n for n, _ in LADDER]
    assert all(v < r["baseline"]["val_mean"]["rmse"] for v in vals)
    assert all(b < a for a, b in zip(vals, vals[1:]))            # each change helped on validation
    assert r["chosen"]["name"] == "degree_3"


def test_clip_matters_for_cubic_terms(r):
    assert r["no_clip"]["val"]["rmse"] > 1.5 * r["ladder"][-1]["val"]["rmse"]


def test_test_set_once(r):
    t = r["test"]
    assert t["final"]["rmse"] < t["numbers"]["rmse"] < t["baseline"]["rmse"]
    assert 0.70 < t["final"]["r2"] < 0.80


def test_error_pattern(r):
    b = r["errors"]["bands"]
    assert b[0]["bias"] > 0 > b[-1]["bias"]                         # cheap overpredicted, capped underpredicted
    assert r["errors"]["within_20"] < r["test"]["final"]["r2"]     # R² is not "share of predictions that are right"


def test_saved_pipeline(r):
    assert PIPELINE_PATH.exists()
    assert r["saved"]["reload_max_diff"] == 0.0
    assert r["sklearn"] is None or r["sklearn"]["max_pred_diff"] < 1e-3
