"""The whole project in one run: look at the data, lock the test set away, beat a baseline, climb a ladder of
linear models one change at a time on the validation set, test the winner ONCE, study its errors, save it.

    python -m src.train

Writes outputs/results.json, outputs/history.npz and outputs/models/house_price_pipeline.pt.
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pandas as pd
import torch

from .config import (GD_LR, GD_STEPS, HISTORY_PATH, LADDER, MODELS_DIR, NO_CLIP_CHECK, OUTPUT_DIR, PIPELINE_PATH,
                     PRICE_CAP, RESULTS_PATH, get_device, set_seed)
from .data import CATEGORICAL, NUMERIC, SKEWED, load_split
from .metrics import scores
from .pipeline import HousePricePipeline, baseline
from .predict import NEW_DISTRICT

BANDS = ((0, 100_000), (100_000, 200_000), (200_000, 300_000), (300_000, PRICE_CAP + 1), (PRICE_CAP + 1, PRICE_CAP + 2))
# the last band holds only the capped districts, recorded as $500,001


def train_gd(x: torch.Tensor, y: torch.Tensor, lr: float, steps: int, device) -> torch.nn.Linear:
    """The four-step loop of the earlier lessons, full batch, starting from w = 0, b = 0."""
    model = torch.nn.Linear(x.shape[1], 1, dtype=torch.float64).to(device)
    torch.nn.init.zeros_(model.weight), torch.nn.init.zeros_(model.bias)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    x, y = x.to(device), y.reshape(-1, 1).to(device)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)   # 1. predict  2. measure the miss
        loss.backward()                                    # 3. gradient
        opt.step()                                         # 4. step
    return model.cpu()


def skew(v: np.ndarray) -> float:
    v = v[~np.isnan(v)]
    return float(((v - v.mean()) ** 3).mean() / v.std() ** 3)


def main() -> None:
    set_seed()
    torch.set_num_threads(1)
    device = get_device(verbose=True)
    d = load_split()
    (t_fit, y_fit), (t_val, y_val), (t_test, y_test), (t_train, y_train) = d["fit"], d["val"], d["test"], d["train"]
    print(f"fit {len(t_fit)} districts, validation {len(t_val)}, test {len(t_test)}")
    res: dict = {}
    hist: dict[str, np.ndarray] = {}

    # 1. Look before you model (training districts only: the test set stays locked).
    all_y = np.concatenate([y_train, y_test])
    occ = t_fit["occupancy"].to_numpy()
    res["data"] = {
        "n": len(all_y), "n_fit": len(t_fit), "n_val": len(t_val), "n_test": len(t_test), "n_train": len(t_train),
        "n_numeric": len(NUMERIC), "missing_bedrooms": int(pd.concat([t_train, t_test])["bedrooms"].isna().sum()),
        "capped_price": int((all_y > PRICE_CAP).sum()), "capped_share": float((all_y > PRICE_CAP).mean()),
        "capped_fit": int((y_fit > PRICE_CAP).sum()),
        "house_age_max": float(t_fit["house_age"].max()),
        "house_age_at_max_fit": int((t_fit["house_age"] == t_fit["house_age"].max()).sum()),
        "price_mean_fit": float(y_fit.mean()), "price_median_fit": float(np.median(y_fit)),
        "occupancy_median_fit": float(np.median(occ)), "occupancy_max_fit": float(occ.max()),
        "occupancy_max_val": float(t_val["occupancy"].max()),
        "skew_raw": {c: skew(t_fit[c].to_numpy()) for c in SKEWED},
        "skew_log": {c: skew(np.log(t_fit[c].to_numpy())) for c in SKEWED},
        "ocean_counts_fit": {k: int(v) for k, v in t_fit[CATEGORICAL].value_counts().items()},
    }
    hist["price_fit"] = y_fit
    hist["occupancy_fit"] = occ

    # 2. A baseline to beat: always the mean (and always the median).
    mean_fit, median_fit = baseline(y_fit), float(np.median(y_fit))
    res["baseline"] = {"mean": mean_fit, "median": median_fit,
                       "val_mean": scores(np.full(len(y_val), mean_fit), y_val),
                       "val_median": scores(np.full(len(y_val), median_fit), y_val)}

    # 3. The ladder: one change per rung, judged on the validation set.
    ladder = []
    for name, cfg in LADDER:
        pipe = HousePricePipeline(**cfg).fit(t_fit, y_fit)
        ladder.append({"name": name, "columns": pipe.transform(t_fit.head(1)).shape[1], "params": pipe.n_parameters(),
                       "fit": scores(pipe.predict(t_fit).numpy(), y_fit), "val": scores(pipe.predict(t_val).numpy(), y_val)})
        hist[f"val_pred_{name}"] = pipe.predict(t_val).numpy()
    res["ladder"] = ladder
    chosen = min(ladder, key=lambda r: r["val"]["rmse"])
    cfg = dict(LADDER)[chosen["name"]]
    res["chosen"] = {"name": chosen["name"], "settings": {k: cfg.get(k, d) for k, d in
                                                         (("log", False), ("clip", None), ("degree", 1), ("onehot", False))}}
    hist["val_true"] = y_val

    # Without the clip, the cubic terms blow up on a district far outside the fitting data.
    p = HousePricePipeline(**NO_CLIP_CHECK).fit(t_fit, y_fit)
    pv = p.predict(t_val).numpy()
    w = int(np.argmax(np.abs(pv - y_val)))
    res["no_clip"] = {"val": scores(pv, y_val), "worst_pred": float(pv[w]), "worst_true": float(y_val[w]),
                      "worst_occupancy": float(t_val["occupancy"][w]), "worst_rooms": float(t_val["rooms"][w]),
                      "worst_z_max": float(((p._numbers(t_val.iloc[[w]]) - p.mean) / p.std).abs().max())}

    # Same answer from gradient descent: the "clip" rung (12 columns) trained by the four-step loop.
    p = HousePricePipeline(**dict(LADDER)["clip"]).fit(t_fit, y_fit)
    gd = train_gd(p.transform(t_fit), torch.tensor(y_fit), GD_LR, GD_STEPS, device)
    with torch.no_grad():
        gd_val = gd(p.transform(t_val)).flatten().numpy()
    res["gd_check"] = {"steps": GD_STEPS, "lr": GD_LR, "val_rmse_gd": scores(gd_val, y_val)["rmse"],
                       "val_rmse_lstsq": scores(p.predict(t_val).numpy(), y_val)["rmse"],
                       "max_pred_diff": float(np.abs(gd_val - p.predict(t_val).numpy()).max())}

    # 4. Test ONCE: refit the chosen recipe (and the two references) on all 16,512 training districts.
    final = HousePricePipeline(**cfg).fit(t_train, y_train)
    line = HousePricePipeline(**dict(LADDER)["numbers"]).fit(t_train, y_train)
    pred = final.predict(t_test).numpy()
    res["test"] = {"baseline": scores(np.full(len(y_test), baseline(y_train)), y_test),
                   "numbers": scores(line.predict(t_test).numpy(), y_test),
                   "final": scores(pred, y_test), "final_params": final.n_parameters()}

    # 5. Where does it miss? Error by true price band.
    err = pred - y_test
    rel = np.abs(err) / y_test
    res["errors"] = {
        "bands": [{"lo": lo, "hi": hi, "n": int(m.sum()), "bias": float(err[m].mean()), "mae": float(np.abs(err[m]).mean())}
                  for lo, hi in BANDS for m in [(y_test >= lo) & (y_test < hi)]],
        "capped_n": int((y_test > PRICE_CAP).sum()), "median_abs": float(np.median(np.abs(err))),
        "within_10": float((rel < 0.10).mean()), "within_20": float((rel < 0.20).mean()),
        "pred_max": float(pred.max()), "pred_over_cap": int((pred > PRICE_CAP).sum()), "negative": int((pred < 0).sum()),
    }
    hist["test_true"], hist["test_pred"] = y_test, pred

    # 6. Save the whole pipeline to one file, load it back in a fresh object, check nothing changed.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final.save(PIPELINE_PATH)
    back = HousePricePipeline.load(PIPELINE_PATH)
    new_price = float(back.predict(NEW_DISTRICT)[0])
    res["saved"] = {"file": PIPELINE_PATH.name, "bytes": PIPELINE_PATH.stat().st_size,
                    "reload_max_diff": float((back.predict(t_test) - final.predict(t_test)).abs().max()),
                    "new_district_price": new_price,
                    "example": {"index": 0, "true": float(y_test[0]), "pred": float(pred[0]),
                                **{k: (None if pd.isna(v) else (v if isinstance(v, str) else float(v)))
                                   for k, v in t_test.iloc[0].items()}}}
    # A model that forgets its preprocessing: the same weights fed raw (unscaled) numbers.
    naive = HousePricePipeline(**dict(LADDER)["numbers"]).fit(t_train, y_train)
    xr = torch.tensor(NEW_DISTRICT[list(NUMERIC)].fillna(naive.median[3].item()).to_numpy(dtype=float))
    with torch.no_grad():
        res["saved"]["weights_only_raw_input"] = float(naive.model(xr).flatten()[0])
        res["saved"]["weights_only_with_prep"] = float(naive.predict(NEW_DISTRICT)[0])

    # 7. scikit-learn builds the same pipeline.
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler
        st = res["chosen"]["settings"]
        j = [NUMERIC.index(c) for c in SKEWED]

        def log_cols(a):
            a = a.copy()
            if st["log"]:
                a[:, j] = np.log(a[:, j])
            return a
        clip = st["clip"] or np.inf
        num = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(log_cols), StandardScaler(),
                            FunctionTransformer(lambda a: np.clip(a, -clip, clip)),
                            PolynomialFeatures(st["degree"], include_bias=False))
        sk = make_pipeline(ColumnTransformer([("num", num, list(NUMERIC)), ("cat", OneHotEncoder(drop="first"), [CATEGORICAL])]),
                           LinearRegression())
        sk.fit(t_train, y_train)
        res["sklearn"] = {"max_pred_diff": float(np.abs(sk.predict(t_test) - pred).max())}
    except ImportError:
        res["sklearn"] = None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **hist)
    print(f"validation picks '{chosen['name']}' ({chosen['val']['rmse']:,.0f} $)")
    t = res["test"]
    print(f"test RMSE: baseline {t['baseline']['rmse']:,.0f} $, 8 numbers {t['numbers']['rmse']:,.0f} $, "
          f"final {t['final']['rmse']:,.0f} $ (R² {t['final']['r2']:.3f})")
    print(f"Wrote {RESULTS_PATH}, {HISTORY_PATH} and {PIPELINE_PATH}")


if __name__ == "__main__":
    main()
