"""Sanity checks on outputs/results.json before any number goes into the video."""
import json

import pytest

from src.config import RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("Run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split_and_features(r):
    d = r["data"]
    assert d["n_train"] + d["n_test"] == d["n_total"] == 20640
    assert d["n_features"] == 8 == len(d["features"])
    assert r["model"]["n_params"] == 9


def test_gradient_descent_matches_closed_form(r):
    for name, a in r["closed_form"]["w_raw"].items():
        assert abs(r["model"]["w_raw"][name] - a) < 1e-3 * max(1.0, abs(a)), name
    assert abs(r["model"]["c_raw"] - r["closed_form"]["c_raw"]) < 0.05


def test_more_features_beat_one_feature_and_baseline(r):
    m = r["metrics"]
    assert m["multiple"]["mae"] < m["income_only"]["mae"] < m["baseline"]["mae"]
    assert m["multiple"]["r2"] > m["income_only"]["r2"] + 0.08
    assert 0.55 < m["multiple"]["r2"] < 0.65
    assert m["income_only"]["r2"] < m["income_location"]["r2"] <= m["multiple"]["r2"]


def test_scaling_matters(r):
    t = r["training"]
    assert t["raw_loss_last"] > 2 * t["loss_last"]          # tiny safe step: still far from the answer
    assert t["raw_big_loss_10"] > 1e6 * t["loss_first"]     # 10x bigger step: explodes


def test_weight_changes_sign_among_other_features(r):
    m = r["model"]
    assert m["w_alone"]["rooms"] > 0 > m["w_raw"]["rooms"]


def test_location_now_separates_same_income(r):
    g = r["groups_40k"]
    assert g["INLAND"]["one_feature"] == pytest.approx(g["NEAR BAY"]["one_feature"])
    assert g["NEAR BAY"]["multiple"] - g["INLAND"]["multiple"] > 50_000
