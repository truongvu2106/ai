"""Train one linear model with three losses, solve least squares in closed form, save every number.

    python -m src.train

Writes outputs/results.json, outputs/history.npz and outputs/models/*.pt.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from .config import (EPOCHS, HISTORY_PATH, LR, MODELS_DIR, OUTPUT_DIR, PRICE_UNIT, RESULTS_PATH, SEED,
                     TYPO_FACTOR, TYPO_FRACTION, HUBER_DELTA, get_device, set_seed)
from .data import FEATURE_NAMES, load_split
from .models import LOSS_NAMES, build_model, count_parameters, least_squares, make_loss


def train_model(model, x, y, loss_name="mse", lr=LR, epochs=EPOCHS):
    """The same four-step loop as before. Only loss_fn changes."""
    loss_fn = make_loss(loss_name)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()          # forget the previous step's gradients
        y_hat = model(x)               # 1. predict
        loss = loss_fn(y_hat, y)       # 2. measure the miss: MSE, MAE or Huber
        loss.backward()                # 3. gradient of that loss
        optimizer.step()               # 4. turn the knobs a little
        history.append(loss.item())
    return history


@torch.no_grad()
def evaluate(model, x, y) -> dict[str, float]:
    """MAE and RMSE in dollars, R squared."""
    err = (model(x) - y).flatten()
    mse = float((err ** 2).mean())
    r2 = 1.0 - float((err ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"mae": float(err.abs().mean()) * PRICE_UNIT, "rmse": mse ** 0.5 * PRICE_UNIT, "r2": r2}


def add_typos(y: torch.Tensor, fraction: float = TYPO_FRACTION, factor: float = TYPO_FACTOR, seed: int = SEED):
    """A copy of y where a few prices got an extra zero (data-entry typos). Returns (y_bad, rows)."""
    rows = np.sort(np.random.default_rng(seed).choice(len(y), int(fraction * len(y)), replace=False))
    y_bad = y.clone()
    y_bad[rows] *= factor
    return y_bad, rows


def constant_losses(y: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MSE and MAE of the constant prediction c, for every c in grid (model with no feature at all)."""
    r = y[None, :] - grid[:, None]
    return (r ** 2).mean(1), np.abs(r).mean(1)


def line(model) -> tuple[float, float]:
    """Slope and intercept of a one-feature model on raw income ($100k per $10k of income)."""
    a, c = model.raw_weights()
    return float(a[0]), c


def main() -> None:
    set_seed()
    torch.set_num_threads(1)   # tensors this small train faster on one CPU thread
    device = get_device(verbose=True)
    x_train, y_train, x_test, y_test = load_split(device)        # [16512, 8] and [4128, 8]
    print(f"train {tuple(x_train.shape)}  test {tuple(x_test.shape)}")
    yt = y_train.cpu().double().numpy().ravel()

    # 1. Why not just add up the residuals? Predict the mean: the residuals sum to zero.
    mean_c, median_c = float(yt.mean()), float(np.median(yt))
    resid_mean = yt - mean_c
    # 2. The best single number under each loss.
    grid = np.linspace(0.0, 5.0, 501)
    mse_c, mae_c = constant_losses(yt, grid)

    # 3. One feature (income), three losses, clean labels vs labels with typos.
    inc_tr, inc_te = x_train[:, :1], x_test[:, :1]
    y_bad, typo_rows = add_typos(y_train)
    lines, metrics, hist, models = {}, {}, {}, {}
    for data_name, yy in (("clean", y_train), ("typos", y_bad)):
        for loss_name in LOSS_NAMES:
            m = build_model(1).to(device).fit_scaler(inc_tr)
            h = train_model(m, inc_tr, yy, loss_name)
            key = f"{loss_name}_{data_name}"
            slope, icpt = line(m)
            lines[key] = {"slope": slope, "intercept": icpt, "final_loss": h[-1]}
            metrics[key] = evaluate(m, inc_te, y_test)                  # always the clean test set
            hist[key] = np.array(h)
            models[key] = m

    # 4. Least squares in closed form vs gradient descent, all eight features (MSE).
    gd = build_model(8).to(device).fit_scaler(x_train)
    start = time.perf_counter()
    gd_hist = train_model(gd, x_train, y_train, "mse")
    gd_seconds = time.perf_counter() - start
    a_gd, c_gd = gd.raw_weights()

    start = time.perf_counter()
    theta = least_squares(x_train, y_train)
    cf_seconds = time.perf_counter() - start
    a_cf, c_cf = theta[:-1], float(theta[-1])
    # step at which gradient descent gets within 0.1% of the least-squares loss
    with torch.no_grad():
        a = torch.cat([x_train.double(), torch.ones(len(x_train), 1, dtype=torch.float64, device=device)], 1)
        r = y_train.double().flatten() - a @ theta
        cf_mse = float((r ** 2).mean())
        orth = (a.T @ r) / len(r)                                   # A^T r / n: should be ~0
        corr = [float(torch.corrcoef(torch.stack([a[:, j], r]))[0, 1]) for j in range(8)]
    steps_to_match = int(np.argmax(np.array(gd_hist) <= cf_mse * 1.001)) + 1

    # Residual histogram of least squares (for the "is the noise Gaussian?" check).
    rr = r.cpu().numpy()
    bins = np.linspace(-4, 4, 41)
    counts, _ = np.histogram(rr, bins)
    sigma = float(rr.std())

    # 5. When the formula breaks: a copied feature (rooms measured twice) makes A^T A singular.
    x_dup = torch.cat([x_train, x_train[:, 2:3] * 2.0], 1)          # "rooms" again, in half-rooms
    a_dup = torch.cat([x_dup.double(), torch.ones(len(x_dup), 1, dtype=torch.float64, device=device)], 1)
    cond_ok = float(torch.linalg.cond(a.T @ a))
    cond_dup = float(torch.linalg.cond(a_dup.T @ a_dup))
    rank_dup = int(torch.linalg.matrix_rank(a_dup))
    lst = torch.linalg.lstsq(a_dup.cpu(), y_train.double().cpu(), driver="gelsd").solution.flatten()
    dup_lstsq_mse = float(((y_train.double().flatten().cpu() - a_dup.cpu() @ lst) ** 2).mean())

    results = {
        "data": {"n_train": len(x_train), "n_test": len(x_test), "n_features": len(FEATURE_NAMES),
                 "features": list(FEATURE_NAMES)},
        "constant": {
            "mean": mean_c * PRICE_UNIT, "median": median_c * PRICE_UNIT,
            "resid_sum_mean": float(resid_mean.sum()) * PRICE_UNIT,
            "resid_abs_mean_at_mean": float(np.abs(resid_mean).mean()) * PRICE_UNIT,
            "argmin_mse": float(grid[mse_c.argmin()]) * PRICE_UNIT, "argmin_mae": float(grid[mae_c.argmin()]) * PRICE_UNIT,
            "mse_at_mean": float(((yt - mean_c) ** 2).mean()), "mae_at_median": float(np.abs(yt - median_c).mean()) * PRICE_UNIT,
        },
        "typos": {"n": int(len(typo_rows)), "fraction": TYPO_FRACTION, "factor": TYPO_FACTOR,
                  "max_bad_price": float(y_bad.max()) * PRICE_UNIT,
                  "mean_clean": mean_c * PRICE_UNIT, "mean_bad": float(y_bad.double().mean()) * PRICE_UNIT,
                  "median_bad": float(y_bad.double().median()) * PRICE_UNIT},
        "lines": lines,
        "metrics": metrics,
        "huber_delta_usd": HUBER_DELTA * PRICE_UNIT,
        "least_squares": {
            "n_params": count_parameters(gd),
            "gd": {"w_raw": dict(zip(FEATURE_NAMES, map(float, a_gd.cpu()))), "c_raw": c_gd,
                   "seconds": gd_seconds, "steps": len(gd_hist), "train_mse": gd_hist[-1],
                   "steps_to_match": steps_to_match},
            "closed_form": {"w_raw": dict(zip(FEATURE_NAMES, map(float, a_cf.cpu()))), "c_raw": c_cf,
                            "seconds": cf_seconds, "train_mse": cf_mse},
            "max_abs_w_diff": float((a_gd.double() - a_cf).abs().max()),
            "orth_max": float(orth.abs().max()), "resid_corr_max": float(np.max(np.abs(corr))),
            "test": evaluate(gd, x_test, y_test),
            "resid_sigma": sigma, "resid_skew": float(((rr - rr.mean()) ** 3).mean() / sigma ** 3),
            "resid_within_1sigma": float((np.abs(rr) <= sigma).mean()),
        },
        "singular": {"cond_ok": cond_ok, "cond_dup": cond_dup, "rank_dup": rank_dup,
                     "n_cols_dup": int(a_dup.shape[1]), "lstsq_mse": dup_lstsq_mse},
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(gd.state_dict(), MODELS_DIR / "least_squares_gd.pt")
    for key, m in models.items():
        torch.save(m.state_dict(), MODELS_DIR / f"income_{key}.pt")
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, grid=grid, mse_c=mse_c, mae_c=mae_c, resid_bins=bins, resid_counts=counts,
                        typo_rows=typo_rows, gd_loss=np.array(gd_hist),
                        **{f"loss_{k}": v for k, v in hist.items()})

    c = results["constant"]
    print(f"mean ${c['mean']:,.0f}  median ${c['median']:,.0f}  sum of residuals at the mean {c['resid_sum_mean']:.2e}")
    for k, v in lines.items():
        print(f"  {k:<12} slope {v['slope']:.4f} icpt {v['intercept']:+.4f}  test MAE ${metrics[k]['mae']:,.0f}"
              f"  RMSE ${metrics[k]['rmse']:,.0f}  R2 {metrics[k]['r2']:.3f}")
    ls = results["least_squares"]
    print(f"GD {gd_seconds:.2f}s vs closed form {cf_seconds * 1000:.1f} ms; max |w diff| {ls['max_abs_w_diff']:.2e};"
          f" A^T r / n max {ls['orth_max']:.1e}; GD matches after {steps_to_match} steps")
    s = results["singular"]
    print(f"cond {s['cond_ok']:.2e} -> {s['cond_dup']:.2e} with a copied column; rank {s['rank_dup']}/{s['n_cols_dup']}")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
