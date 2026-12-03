"""Train Multiple Linear Regression with PyTorch and save every number the lesson talks about.

    python -m src.train

Writes outputs/results.json, outputs/history.npz and outputs/models/*.pt.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from .config import (EPOCHS, HISTORY_PATH, LR, LR_RAW_BIG, LR_RAW_SAFE, MODELS_DIR, OUTPUT_DIR, PRICE_CAP,
                     PRICE_UNIT, RAW_BIG_EPOCHS, RESULTS_PATH, SNAPSHOTS, get_device, set_seed)
from .data import FEATURE_NAMES, FEATURES, load_dataframe, load_split, same_income_groups, split_indices, xy_arrays
from .models import build_model, count_parameters


def train_model(model, x, y, lr=LR, epochs=EPOCHS):
    """Exactly the loop of the previous lesson: only the shape of x changed."""
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()          # forget the previous step's gradients
        y_hat = model(x)               # 1. predict: one number per district
        loss = loss_fn(y_hat, y)       # 2. measure the miss (MSE)
        loss.backward()                # 3. gradient: one direction per knob
        optimizer.step()               # 4. turn all knobs a little
        history.append(loss.item())
    return history


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """MSE in model units ($100k squared); MAE and RMSE in dollars; R squared."""
    err = (model(x) - y).flatten()
    mse = float((err ** 2).mean())
    r2 = 1.0 - float((err ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"mse": mse, "mae": float(err.abs().mean()) * PRICE_UNIT, "rmse": mse ** 0.5 * PRICE_UNIT, "r2": r2}


def closed_form(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Least squares on [x, 1] (what scikit-learn's LinearRegression computes)."""
    a = np.hstack([x.astype(np.float64), np.ones((len(x), 1))])
    coef, *_ = np.linalg.lstsq(a, y.astype(np.float64), rcond=None)
    return coef[:-1], float(coef[-1])


def main() -> None:
    set_seed()
    torch.set_num_threads(1)   # tensors this small train faster on one CPU thread
    device = get_device(verbose=True)
    df = load_dataframe()
    x_train, y_train, x_test, y_test = load_split(device)        # [16512, 8] and [4128, 8]
    print(f"train {tuple(x_train.shape)}  test {tuple(x_test.shape)}")

    baseline = build_model("baseline_mean").to(device).fit(y_train)

    # The previous lesson's model, one feature (income), for comparison.
    one = build_model("income_only").to(device).fit_scaler(x_train[:, :1])
    train_model(one, x_train[:, :1], y_train)

    # Income + location only (3 features): how much do the other five add?
    geo_cols = [FEATURE_NAMES.index(n) for n in ("income", "latitude", "longitude")]
    geo = build_model("multiple", n_features=3).to(device).fit_scaler(x_train[:, geo_cols])
    train_model(geo, x_train[:, geo_cols], y_train)

    # Multiple Linear Regression: 8 weights + 1 bias, on standardized features.
    model = build_model("multiple").to(device).fit_scaler(x_train)
    start = time.perf_counter()
    history = train_model(model, x_train, y_train)
    seconds = time.perf_counter() - start
    w_std = model.linear.weight.detach().flatten().cpu()
    a_raw, c_raw = model.raw_weights()
    print(f"trained in {seconds:.2f} s; train MSE {history[0]:.3f} -> {history[-1]:.4f}")

    # Same answer in closed form, on raw features.
    xs, ys = x_train.cpu().numpy(), y_train.cpu().numpy().ravel()
    a_cf, c_cf = closed_form(xs, ys)

    # Each feature alone (simple regression slope) vs the same feature among the others.
    alone = {name: float(closed_form(xs[:, [j]], ys)[0][0]) for j, name in enumerate(FEATURE_NAMES)}

    # Without scaling: the same model on raw features.
    raw_safe = build_model("multiple_raw").to(device)
    history_raw = train_model(raw_safe, x_train, y_train, lr=LR_RAW_SAFE)
    raw_big = build_model("multiple_raw").to(device)
    history_raw_big = train_model(raw_big, x_train, y_train, lr=LR_RAW_BIG, epochs=RAW_BIG_EPOCHS)

    # The weights while they learn (full batch is deterministic, so retraining k steps = step k).
    snaps = []
    for k in SNAPSHOTS:
        m = build_model("multiple").to(device).fit_scaler(x_train)
        train_model(m, x_train, y_train, epochs=k)
        snaps.append({"step": k, "w": m.linear.weight.detach().flatten().cpu().tolist(),
                      "b": m.linear.bias.item()})

    # Same income, different location: the case the one-feature line could not tell apart.
    train_idx, _ = split_indices(len(df))
    x_all, y_all = xy_arrays(df, train_idx)
    groups = {}
    with torch.no_grad():
        for name, rows in same_income_groups(df).items():
            xg = torch.from_numpy(x_all[rows]).to(device)
            groups[name] = {
                "n": int(len(rows)),
                "actual_median": float(np.median(y_all[rows]) * PRICE_UNIT),
                "one_feature": float(one(xg[:, :1]).median() * PRICE_UNIT),
                "multiple": float(model(xg).median() * PRICE_UNIT),
            }

    test_multi = evaluate(model, x_test, y_test)
    capped = (y_test >= (PRICE_CAP - 1) / PRICE_UNIT).flatten()
    with torch.no_grad():
        err = ((model(x_test) - y_test).abs().flatten() * PRICE_UNIT)
    results = {
        "data": {
            "n_total": len(df), "n_train": len(x_train), "n_test": len(x_test), "n_features": len(FEATURE_NAMES),
            "n_missing_bedrooms": int(df["total_bedrooms"].isna().sum()),
            "n_capped": int((df["median_house_value"] >= PRICE_CAP).sum()),
            "features": [{"name": n, "meaning": m, "unit": u,
                          "mean": float(model.mean[j]), "std": float(model.std[j]),
                          "min": float(x_train[:, j].min()), "max": float(x_train[:, j].max())}
                         for j, (n, m, u) in enumerate(FEATURES)],
        },
        "model": {
            "n_params": count_parameters(model), "b": model.linear.bias.item(),
            "w_std": dict(zip(FEATURE_NAMES, map(float, w_std))),
            "w_raw": dict(zip(FEATURE_NAMES, map(float, a_raw.cpu()))), "c_raw": c_raw,
            "w_alone": alone,
        },
        "closed_form": {"w_raw": dict(zip(FEATURE_NAMES, map(float, a_cf))), "c_raw": c_cf},
        "metrics": {
            "baseline": {k: v for k, v in evaluate(baseline, x_test, y_test).items() if k != "mse"},
            "income_only": {k: v for k, v in evaluate(one, x_test[:, :1], y_test).items() if k != "mse"},
            "income_location": {k: v for k, v in evaluate(geo, x_test[:, geo_cols], y_test).items() if k != "mse"},
            "multiple": {k: v for k, v in test_multi.items() if k != "mse"},
            "multiple_train_mse": history[-1], "multiple_test_mse": test_multi["mse"],
        },
        "groups_40k": groups,
        "failure": {"mae_capped": float(err[capped].mean()), "mae_other": float(err[~capped].mean()),
                    "n_capped_test": int(capped.sum())},
        "training": {
            "lr": LR, "steps": len(history), "seconds": seconds, "device": device.type,
            "loss_first": history[0], "loss_10": history[9], "loss_100": history[99], "loss_last": history[-1],
            "raw_lr_safe": LR_RAW_SAFE, "raw_loss_last": history_raw[-1],
            "raw_w_income": raw_safe.linear.weight.flatten()[0].item(),
            "raw_lr_big": LR_RAW_BIG, "raw_big_loss_10": history_raw_big[9],
            "snapshots": snaps,
        },
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, loss=np.array(history), loss_raw=np.array(history_raw),
                        loss_raw_big=np.array(history_raw_big))
    for name, m in (("baseline_mean", baseline), ("income_only", one), ("multiple", model)):
        torch.save(m.state_dict(), MODELS_DIR / f"{name}.pt")

    mo, m1, mb = results["metrics"]["multiple"], results["metrics"]["income_only"], results["metrics"]["baseline"]
    print(f"Test R^2: baseline {mb['r2']:.3f}, income only {m1['r2']:.3f}, 8 features {mo['r2']:.3f}")
    print(f"Test MAE: ${mb['mae']:,.0f} -> ${m1['mae']:,.0f} -> ${mo['mae']:,.0f}")
    for n in FEATURE_NAMES:
        print(f"  {n:<11} w_std {results['model']['w_std'][n]:+.3f}  raw {results['model']['w_raw'][n]:+.5f}"
              f"  alone {alone[n]:+.5f}")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
