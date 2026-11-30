"""Same data, same linear model: only the preprocessing changes. Save every number the video shows.

    python -m src.train

Writes outputs/results.json, outputs/history.npz and outputs/models/final.pt.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from .config import (EPOCHS, HISTORY_PATH, LR, MODELS_DIR, OUTPUT_DIR, PAIR, PAIR_STEPS, PRICE_UNIT,
                     RAW_LR_FRACTION, RESULTS_PATH, get_device, set_seed)
from .data import CATEGORICAL, NUMERIC, load_split
from .models import build_model, count_parameters, design, hessian, least_squares, predict
from .preprocess import Preprocessor


def train_model(model, x, y, lr=LR, epochs=EPOCHS):
    """The same four-step loop as the previous lessons. Stops early if the loss blows up."""
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)     # 1. predict  2. measure the miss
        loss.backward()                 # 3. gradient
        optimizer.step()                # 4. step
        history.append(loss.item())
        if not math.isfinite(history[-1]):
            break
    return history


@torch.no_grad()
def scores(y_hat: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """MAE and RMSE in dollars, R squared."""
    err = (y_hat.flatten().double().cpu() - y.flatten().double().cpu())
    if not torch.isfinite(err).all():
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    mse = float((err ** 2).mean())
    r2 = 1.0 - float((err ** 2).sum() / ((y.double().cpu() - y.double().cpu().mean()) ** 2).sum())
    return {"mae": float(err.abs().mean()) * PRICE_UNIT, "rmse": mse ** 0.5 * PRICE_UNIT, "r2": r2}


def spectrum(x: torch.Tensor) -> dict[str, float]:
    """Largest and smallest Hessian eigenvalue, their ratio, and the largest stable learning rate."""
    ev = torch.linalg.eigvalsh(hessian(x))
    hi, lo = float(ev[-1]), float(ev[0])
    return {"eig_max": hi, "eig_min": lo, "condition": hi / lo, "lr_max": 2.0 / hi}


def gd_run(x, y, lr, device, epochs=EPOCHS):
    model = build_model(x.shape[1]).to(device).double()
    hist = train_model(model, x.to(device), y.to(device), lr=lr, epochs=epochs)
    return model, hist


def steps_within(hist, target, tol=1.001):
    ok = np.flatnonzero(np.array(hist) <= target * tol)
    return int(ok[0]) + 1 if len(ok) else None


def pair_path(x2: torch.Tensor, y: torch.Tensor, lr: float, steps: int) -> np.ndarray:
    """Gradient descent on two centered features (the bias then sits at mean(y) and drops out).
    Returns the path of (w1, w2) from (0, 0)."""
    xc = x2 - x2.mean(0)
    yc = y.flatten() - y.mean()
    w = torch.zeros(2, dtype=torch.float64)
    path = [w.clone()]
    for _ in range(steps):
        grad = 2.0 * xc.T @ (xc @ w - yc) / len(yc)
        w = w - lr * grad
        path.append(w.clone())
    return torch.stack(path).numpy()


def main() -> None:
    set_seed()
    torch.set_num_threads(1)
    device = get_device(verbose=True)
    t_train, y_tr, t_test, y_te = load_split()
    y_train = torch.tensor(y_tr).unsqueeze(1)
    y_test = torch.tensor(y_te).unsqueeze(1)
    print(f"train {len(t_train)} districts, test {len(t_test)}")

    # 0. What the raw table looks like.
    num = t_train[list(NUMERIC)]
    ranges = {c: {"min": float(num[c].min()), "max": float(num[c].max()),
                  "mean": float(num[c].mean()), "std": float(num[c].std(ddof=0))} for c in NUMERIC}
    missing = {"train": int(num["bedrooms"].isna().sum()), "test": int(t_test["bedrooms"].isna().sum()),
               "total": int(num["bedrooms"].isna().sum() + t_test["bedrooms"].isna().sum())}
    counts = t_train[CATEGORICAL].value_counts().sort_index()
    category_counts = {k: int(v) for k, v in counts.items()}
    category_mean_price = {k: float(y_tr[(t_train[CATEGORICAL] == k).to_numpy()].mean()) * PRICE_UNIT
                           for k in category_counts}

    # 1. A gap is a NaN, and one NaN poisons the whole loss.
    p_nan = Preprocessor(scale="none", encode="none", impute=False).fit(t_train)
    x_nan = p_nan.transform(t_train)
    _, hist_nan = gd_run(x_nan, y_train, LR, device, epochs=3)
    bedrooms_median = float(p_nan.median[NUMERIC.index("bedrooms")])

    # 2. Three ways to scale the eight numbers. Same model, same loss.
    preps = {s: Preprocessor(scale=s, encode="none").fit(t_train) for s in ("none", "standard", "minmax")}
    xs = {s: (p.transform(t_train), p.transform(t_test)) for s, p in preps.items()}
    spec = {s: spectrum(x) for s, (x, _) in xs.items()}
    occ = NUMERIC.index("occupancy")
    minmax_occupancy = {"max": float(preps["minmax"].max[occ]),
                        "p99_scaled": float(xs["minmax"][0][:, occ].quantile(0.99)),
                        "median_scaled": float(xs["minmax"][0][:, occ].median())}

    gd, hist = {}, {}
    # 2a. The learning rate that works after scaling (0.1) on raw features.
    _, hist["raw_lr01"] = gd_run(xs["none"][0], y_train, LR, device)
    # 2b. Each scaling at its own best stable learning rate, and standard at 0.1.
    runs = {"raw_best": ("none", RAW_LR_FRACTION * spec["none"]["lr_max"]),
            "minmax_best": ("minmax", RAW_LR_FRACTION * spec["minmax"]["lr_max"]),
            "standard": ("standard", LR)}
    models = {}
    for key, (s, lr) in runs.items():
        m, h = gd_run(xs[s][0], y_train, lr, device)
        models[key], hist[key] = m, h
        with torch.no_grad():
            gd[key] = {"scale": s, "lr": lr, "steps": len(h), "train_mse": h[-1],
                       "test": scores(m(xs[s][1].to(device)), y_test)}

    # 2c. The closed form does not care about scale: identical predictions, different weights.
    cf = {s: least_squares(x, y_train) for s, (x, _) in xs.items()}
    cf_pred = {s: predict(cf[s], xs[s][1]) for s in xs}
    cf_scores = {s: scores(cf_pred[s], y_test) for s in xs}
    cf_train_mse = {s: float(((predict(cf[s], xs[s][0]) - y_train.flatten()) ** 2).mean()) for s in xs}
    pred_diff = max(float((cf_pred[s] - cf_pred["none"]).abs().max()) for s in xs) * PRICE_UNIT
    for key in gd:
        gd[key]["steps_to_match"] = steps_within(hist[key], cf_train_mse[gd[key]["scale"]])
        gd[key]["gap_to_best"] = gd[key]["train_mse"] / cf_train_mse[gd[key]["scale"]] - 1.0
    income = NUMERIC.index("income")
    weights_income = {s: float(cf[s][income]) for s in xs}

    # 3. Two features, drawn: contours and gradient-descent paths, raw (centered) vs standardized.
    #    Each side gets its own best learning rate 2 / (λmax + λmin).
    j1, j2 = NUMERIC.index(PAIR[0]), NUMERIC.index(PAIR[1])
    pair = {}
    for name, x in (("raw", xs["none"][0]), ("standard", xs["standard"][0])):
        x2 = x[:, [j1, j2]]
        xc = x2 - x2.mean(0)
        h2 = 2.0 * xc.T @ xc / len(xc)
        ev = torch.linalg.eigvalsh(h2)
        lr = 2.0 / float(ev[-1] + ev[0])        # the best fixed learning rate for a quadratic bowl
        yc = y_train.flatten() - y_train.mean()
        w_star = torch.linalg.solve(h2, 2.0 * xc.T @ yc / len(yc))
        path = pair_path(x2, y_train, lr, PAIR_STEPS)
        dist = np.linalg.norm(path - w_star.numpy(), axis=1)
        pair[name] = {"hessian": h2.tolist(), "eig": ev.tolist(), "condition": float(ev[-1] / ev[0]),
                      "lr": lr, "w_star": w_star.tolist(), "path": path.tolist(),
                      "dist_start": float(dist[0]), "dist_end": float(dist[-1]),
                      "loss_start": float((yc ** 2).mean()),
                      "loss_star": float(((yc - xc @ w_star) ** 2).mean())}

    # 4. Fit on the training set only, then reuse. A new district is a table with ONE row.
    p_std = preps["standard"]
    z_test_mean = {c: float(v) for c, v in zip(NUMERIC, xs["standard"][1].mean(0))}
    one = t_test.iloc[[0]]
    refit = Preprocessor(scale="standard", encode="none").fit(one).transform(one)
    new_row = {"income": float(one["income"].iloc[0]), "ocean": str(one[CATEGORICAL].iloc[0]),
               "z_income": float(p_std.transform(one)[0, income]),
               "refit_std_income": 0.0, "refit_z_is_nan": bool(torch.isnan(refit).all())}

    # 5. The text column: nothing, integer codes (two arbitrary orders), one-hot (all, or drop one).
    alpha = sorted(t_train[CATEGORICAL].unique())
    other = ["INLAND", "<1H OCEAN", "NEAR OCEAN", "NEAR BAY", "ISLAND"]      # another order, just as arbitrary
    encs = {"none": Preprocessor(encode="none"),
            "ordinal_alpha": Preprocessor(encode="ordinal"),
            "ordinal_other": Preprocessor(encode="ordinal", order=other),
            "onehot_all": Preprocessor(encode="onehot"),
            "onehot_drop": Preprocessor(encode="onehot_drop")}
    enc = {}
    enc_pred = {}
    for k, p in encs.items():
        p.fit(t_train)
        xtr, xte = p.transform(t_train), p.transform(t_test)
        th = least_squares(xtr, y_train)
        a = design(xtr)
        enc_pred[k] = predict(th, xte)
        enc[k] = {"n_columns": int(a.shape[1]), "rank": int(torch.linalg.matrix_rank(a)),
                  "condition": float(torch.linalg.cond(a.T @ a)),
                  "test": scores(enc_pred[k], y_test), "names": p.feature_names()}
        if k.startswith("ordinal"):
            enc[k]["code_weight"] = float(th[len(NUMERIC)]) * PRICE_UNIT
            enc[k]["order"] = p.categories
        if k == "onehot_drop":
            enc[k]["weights"] = {n: float(w) * PRICE_UNIT for n, w in zip(p.feature_names()[len(NUMERIC):],
                                                                          th[len(NUMERIC):-1])}
    onehot_same = float((enc_pred["onehot_all"] - enc_pred["onehot_drop"]).abs().max()) * PRICE_UNIT
    example_rows = {}
    for c in alpha:
        i = int(np.flatnonzero((t_test[CATEGORICAL] == c).to_numpy())[0])
        example_rows[c] = encs["onehot_all"].transform(t_test.iloc[[i]])[0, len(NUMERIC):].int().tolist()

    # 6. The whole recipe, then the same training loop as before.
    prep = Preprocessor(scale="standard", encode="onehot_drop").fit(t_train)
    x_tr, x_te = prep.transform(t_train), prep.transform(t_test)
    final_model, hist["final"] = gd_run(x_tr, y_train, LR, device)
    th_final = least_squares(x_tr, y_train)
    final_cf_mse = float(((predict(th_final, x_tr) - y_train.flatten()) ** 2).mean())
    with torch.no_grad():
        final = {"n_features": int(x_tr.shape[1]), "n_params": count_parameters(final_model),
                 "lr": LR, "steps": len(hist["final"]), "train_mse": hist["final"][-1],
                 "steps_to_match": steps_within(hist["final"], final_cf_mse),
                 "test": scores(final_model(x_te.to(device)), y_test),
                 "closed_form_test": enc["onehot_drop"]["test"]}
        y_one = float(final_model(prep.transform(one).to(device))) * PRICE_UNIT
    new_row.update({"pred": y_one, "true": float(y_te[0]) * PRICE_UNIT})

    # 7. The same recipe in scikit-learn gives the same numbers.
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    ct = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(NUMERIC)),
        ("cat", OneHotEncoder(drop="first"), [CATEGORICAL]),
    ], sparse_threshold=0.0)
    ct.fit(t_train)
    sk_diff = float(np.abs(ct.transform(t_test) - x_te.numpy()).max())

    results = {
        "data": {"n_train": len(t_train), "n_test": len(t_test), "numeric": list(NUMERIC),
                 "categorical": CATEGORICAL, "ranges": ranges, "categories": alpha,
                 "category_counts": category_counts, "category_mean_price": category_mean_price},
        "missing": {**missing, "bedrooms_median": bedrooms_median, "loss_with_nan": [str(v) for v in hist_nan]},
        "spectrum": spec,
        "minmax_occupancy": minmax_occupancy,
        "raw_lr01": {"lr": LR, "steps_until_blowup": len(hist["raw_lr01"]),
                     "first_losses": hist["raw_lr01"][:6]},
        "gd": gd,
        "closed_form": {"test": cf_scores, "train_mse": cf_train_mse, "max_pred_diff_usd": pred_diff,
                        "w_income": weights_income},
        "pair": {"features": list(PAIR), "steps": PAIR_STEPS, **pair},
        "fit_on_train": {"z_test_mean": z_test_mean, "new_row": new_row,
                         "train_mean_income": float(p_std.mean[income]), "train_std_income": float(p_std.std[income])},
        "encoding": {**enc, "onehot_same_pred_usd": onehot_same, "example_rows": example_rows},
        "final": final,
        "sklearn_max_diff": sk_diff,
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": final_model.state_dict(), "median": prep.median, "mean": prep.mean, "std": prep.std,
                "categories": prep.categories}, MODELS_DIR / "final.pt")
    RESULTS_PATH.write_text(json.dumps(results, indent=2, allow_nan=True), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **{f"loss_{k}": np.array(v) for k, v in hist.items()},
                        pair_raw=np.array(pair["raw"]["path"]), pair_standard=np.array(pair["standard"]["path"]))

    print(f"missing bedrooms: {missing}; loss with NaN: {hist_nan}")
    for s, v in spec.items():
        print(f"  {s:<9} cond {v['condition']:.3g}  lr_max {v['lr_max']:.3g}")
    print(f"raw at lr 0.1: blew up after {len(hist['raw_lr01'])} steps, losses {hist['raw_lr01'][:6]}")
    for k, v in gd.items():
        print(f"  GD {k:<12} lr {v['lr']:.3g}  train {v['train_mse']:.4f}  test RMSE ${v['test']['rmse']:,.0f}"
              f"  match {v['steps_to_match']}  gap {v['gap_to_best']:.3%}")
    print(f"closed form RMSE {[round(v['rmse']) for v in cf_scores.values()]}  max pred diff ${pred_diff:.2e}")
    for k in ("raw", "standard"):
        print(f"  pair {k}: cond {pair[k]['condition']:.1f}  dist {pair[k]['dist_start']:.3f} -> {pair[k]['dist_end']:.4f}")
    for k, v in enc.items():
        print(f"  enc {k:<14} cols {v['n_columns']} rank {v['rank']} cond {v['condition']:.2e} RMSE ${v['test']['rmse']:,.0f}")
    print(f"final GD: test RMSE ${final['test']['rmse']:,.0f}, match after {final['steps_to_match']} steps; sklearn diff {sk_diff:.1e}")
    print(f"new row: {new_row}")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
