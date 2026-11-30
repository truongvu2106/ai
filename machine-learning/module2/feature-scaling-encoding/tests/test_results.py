"""The numbers the video shows: run `python -m src.train` first."""
import json
import math

import pytest

from src.config import RESULTS_PATH


@pytest.fixture(scope="module")
def r():
    if not RESULTS_PATH.exists():
        pytest.skip("run `python -m src.train` first")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_split_and_gaps(r):
    assert (r["data"]["n_train"], r["data"]["n_test"]) == (16512, 4128)
    assert r["missing"]["total"] == 207
    assert r["missing"]["loss_with_nan"][0] == "nan"


def test_raw_features_blow_up_at_lr_01(r):
    assert r["raw_lr01"]["steps_until_blowup"] < 100
    assert r["spectrum"]["none"]["condition"] > 1e9 > r["spectrum"]["standard"]["condition"] * 1e6


def test_standardized_gd_reaches_closed_form(r):
    gd = r["gd"]
    assert gd["standard"]["steps_to_match"] is not None
    assert gd["raw_best"]["gap_to_best"] > 0.5            # raw: far from the best loss after 1000 steps
    assert gd["minmax_best"]["gap_to_best"] > 0.01


def test_closed_form_is_scale_invariant(r):
    rmse = [v["rmse"] for v in r["closed_form"]["test"].values()]
    assert max(rmse) - min(rmse) < 1e-3
    assert r["closed_form"]["max_pred_diff_usd"] < 1e-3


def test_encoding(r):
    e = r["encoding"]
    assert e["onehot_all"]["rank"] == e["onehot_all"]["n_columns"] - 1     # the dummy trap
    assert e["onehot_drop"]["rank"] == e["onehot_drop"]["n_columns"]
    assert e["onehot_same_pred_usd"] < 1e-3
    assert e["onehot_drop"]["test"]["rmse"] < e["ordinal_alpha"]["test"]["rmse"] < e["none"]["test"]["rmse"]
    assert e["ordinal_alpha"]["test"]["rmse"] != pytest.approx(e["ordinal_other"]["test"]["rmse"], abs=1.0)


def test_fit_on_train_only(r):
    assert r["fit_on_train"]["new_row"]["refit_z_is_nan"]
    assert all(abs(v) < 0.1 for v in r["fit_on_train"]["z_test_mean"].values())


def test_final_and_sklearn(r):
    assert r["final"]["n_params"] == 13
    assert abs(r["final"]["test"]["rmse"] - r["final"]["closed_form_test"]["rmse"]) < 500
    assert r["sklearn_max_diff"] < 1e-9
    assert math.isfinite(r["final"]["test"]["r2"])
