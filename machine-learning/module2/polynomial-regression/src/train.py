"""Price against latitude, then all eight features: bend the linear model with polynomial features,
and let a validation set choose how much to bend. Save every number the video shows.

    python -m src.train

Writes outputs/results.json, outputs/history.npz and outputs/models/{latitude_degree_<d>,gd_degree_3}.pt.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from .config import (FEATURE, GD_DEGREES, GD_MAX_STEPS, HISTORY_PATH, MAX_DEGREE, MODELS_DIR, MULTI_MAX_DEGREE,
                     OUTPUT_DIR, PRICE_UNIT, RESULTS_PATH, SHOW_DEGREES, SIZE_REPEATS, SIZES, SMALL_DEGREES, SMALL_N,
                     SMALL_REPEATS, SMALL_SEED, get_device, set_seed)
from .data import NUMERIC, column, load_split
from .features import Standardizer, n_poly_columns, poly_features, poly_features_multi
from .models import build_model, count_parameters, hessian, least_squares, predict, to_model

EPS = torch.finfo(torch.float64).eps


def train_model(model, x, y, lr, epochs, target=None):
    """The same four-step loop as the previous lessons. Stops once the loss is within 0.1% of `target`."""
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)     # 1. predict  2. measure the miss
        loss.backward()                 # 3. gradient
        optimizer.step()                # 4. step
        history.append(loss.item())
        if not math.isfinite(history[-1]) or (target is not None and history[-1] <= target * 1.001):
            break
    return history


def rmse(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    """Root mean squared error in dollars."""
    return float(((y_hat.double().cpu() - y.double().cpu()) ** 2).mean().sqrt()) * PRICE_UNIT


def r2(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    y = y.double().cpu()
    return 1.0 - float(((y_hat.double().cpu() - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def fit_degree(x_fit, y_fit, degree):
    """Standardize the one feature on the fitting set, raise it to powers, solve least squares.
    Returns a predict function for raw inputs."""
    scaler = Standardizer().fit(x_fit)
    if degree == 0:
        b = y_fit.mean()
        return lambda x: torch.full((len(x), 1), float(b), dtype=torch.float64)
    theta = least_squares(poly_features(scaler.transform(x_fit), degree), y_fit)
    return lambda x: predict(theta, poly_features(scaler.transform(x), degree))


def condition(a: torch.Tensor) -> float | None:
    """lambda_max / lambda_min of the Hessian, or None when float64 cannot even tell it from singular."""
    ev = torch.linalg.eigvalsh(hessian(a))
    hi, lo = float(ev[-1]), float(ev[0])
    return hi / lo if lo > hi * EPS * len(ev) else None


def local_maxima(xs: np.ndarray, ys: np.ndarray) -> list[float]:
    i = np.flatnonzero((ys[1:-1] > ys[:-2]) & (ys[1:-1] > ys[2:])) + 1
    return [float(xs[k]) for k in i]


def main() -> None:
    set_seed()
    torch.set_num_threads(1)
    device = get_device(verbose=True)
    data = load_split()
    (x_fit, y_fit), (x_val, y_val), (x_test, y_test) = data["fit"], data["val"], data["test"]
    print(f"fit {len(x_fit)} districts, validation {len(x_val)}, test {len(x_test)}")
    lat_fit, lat_val, lat_test = (column(x, FEATURE) for x in (x_fit, x_val, x_test))
    lo, hi = float(lat_fit.min()), float(lat_fit.max())
    grid = torch.linspace(lo, hi, 241, dtype=torch.float64).unsqueeze(1)
    res: dict = {"data": {"n_fit": len(x_fit), "n_val": len(x_val), "n_test": len(x_test),
                          "n_train": len(x_fit) + len(x_val), "feature": FEATURE, "lat_min": lo, "lat_max": hi,
                          "price_mean": float(y_fit.mean()) * PRICE_UNIT}}
    hist: dict[str, np.ndarray] = {"grid": grid.flatten().numpy()}

    # Average price in half-degree bands of latitude: the shape a straight line cannot follow.
    edges = np.arange(math.floor(lo * 2) / 2, hi + 0.5, 0.5)
    bands = []
    for a in edges[:-1]:
        m = ((lat_fit >= a) & (lat_fit < a + 0.5)).flatten()
        if int(m.sum()) >= 15:
            bands.append({"lat": float(a + 0.25), "n": int(m.sum()), "price": float(y_fit[m].mean()) * PRICE_UNIT})
    res["bands"] = bands

    # 1. One feature, degrees 0..15 on all 13,210 fitting districts; the validation set picks the degree.
    sweep = []
    for d in range(MAX_DEGREE + 1):
        f = fit_degree(lat_fit, y_fit, d)
        sweep.append({"degree": d, "fit_rmse": rmse(f(lat_fit), y_fit), "val_rmse": rmse(f(lat_val), y_val),
                      "val_r2": r2(f(lat_val), y_val)})
        if d in SHOW_DEGREES or d == MAX_DEGREE:
            hist[f"curve_{d}"] = f(grid).flatten().numpy() * PRICE_UNIT
    best = min(sweep, key=lambda s: s["val_rmse"])["degree"]
    f_best, f_line = fit_degree(lat_fit, y_fit, best), fit_degree(lat_fit, y_fit, 1)
    hist["curve_best"] = f_best(grid).flatten().numpy() * PRICE_UNIT
    res["sweep"] = sweep
    res["best_degree"] = best
    res["line"] = {"val_r2": sweep[1]["val_r2"], "test_rmse": rmse(f_line(lat_test), y_test), "test_r2": r2(f_line(lat_test), y_test)}
    res["chosen"] = {"degree": best, "test_rmse": rmse(f_best(lat_test), y_test), "test_r2": r2(f_best(lat_test), y_test),
                     "val_r2": sweep[best]["val_r2"],
                     "peaks": local_maxima(hist["grid"], hist["curve_best"])}

    # 2. Raise raw latitude (32.5..41.9) to powers and the columns become nearly the same column.
    cond = []
    for d in range(1, 13):
        raw = poly_features(lat_fit, d)
        std = poly_features(Standardizer().fit(lat_fit).transform(lat_fit), d)
        cond.append({"degree": d, "raw": condition(raw), "standard": condition(std),
                     "raw_max_value": float(raw.abs().max())})
    z = Standardizer().fit(lat_fit).transform(lat_fit)
    corr = lambda a, b: float(torch.corrcoef(torch.cat([a, b], 1).T)[0, 1])
    res["conditioning"] = {"table": cond, "corr_raw": corr(lat_fit, lat_fit ** 2), "corr_standard": corr(z, z ** 2)}

    # 3. Gradient descent on standardized powers: same loop, but more powers = more steps.
    gd = []
    for d in GD_DEGREES:
        xp = poly_features(z, d)
        theta = least_squares(xp, y_fit)
        best_loss = float(((predict(theta, xp) - y_fit) ** 2).mean())
        lr = 0.9 * 2.0 / float(torch.linalg.eigvalsh(hessian(xp))[-1])
        model = build_model(d).to(device)
        h = train_model(model, xp.to(device), y_fit.to(device), lr, GD_MAX_STEPS, target=best_loss)
        done = h[-1] <= best_loss * 1.001
        gd.append({"degree": d, "lr": lr, "steps": len(h) if done else None, "gap": h[-1] / best_loss - 1,
                   "condition": condition(xp)})
        if d == 3:
            hist["gd_loss_3"] = np.array(h)
            gd3 = model
    res["gd"] = gd

    # 4. Twenty districts: a high degree threads every point and misses everything else.
    fit_idx = np.arange(len(x_fit))
    small = np.random.default_rng(SMALL_SEED).choice(fit_idx, SMALL_N, replace=False)
    xs, ys = lat_fit[small], y_fit[small]
    curve = []
    for d in range(13):
        f = fit_degree(xs, ys, d)
        curve.append({"degree": d, "fit_rmse": rmse(f(xs), ys), "val_rmse": rmse(f(lat_val), y_val)})
        if d in SMALL_DEGREES:
            hist[f"small_curve_{d}"] = f(grid).flatten().numpy() * PRICE_UNIT
    hist["small_lat"], hist["small_price"] = xs.flatten().numpy(), ys.flatten().numpy() * PRICE_UNIT
    small_best = min(curve, key=lambda s: s["val_rmse"])["degree"]
    rng = np.random.default_rng(SMALL_SEED + 1000)
    worse, rep_best = 0, []
    for _ in range(SMALL_REPEATS):
        i = rng.choice(fit_idx, SMALL_N, replace=False)
        v = [rmse(fit_degree(lat_fit[i], y_fit[i], d)(lat_val), y_val) for d in range(13)]
        worse += v[SMALL_DEGREES[-1]] > v[SMALL_DEGREES[1]]
        rep_best.append(int(np.argmin(v)))
    res["small"] = {"n": SMALL_N, "seed": SMALL_SEED, "sweep": curve, "best_degree": small_best,
                    "repeats": SMALL_REPEATS, "high_worse_than_low": int(worse),
                    "high": SMALL_DEGREES[-1], "low": SMALL_DEGREES[1],
                    "median_best_degree": float(np.median(rep_best))}

    # 5. More data supports more bends: the degree the validation set picks, per training-set size.
    sizes = []
    for n in SIZES:
        bests = []
        for _ in range(SIZE_REPEATS):
            i = rng.choice(fit_idx, n, replace=False)
            v = [rmse(fit_degree(lat_fit[i], y_fit[i], d)(lat_val), y_val) for d in range(MAX_DEGREE + 1)]
            bests.append(int(np.argmin(v)))
        sizes.append({"n": n, "median_best_degree": float(np.median(bests))})
    sizes.append({"n": len(x_fit), "median_best_degree": float(best)})
    res["sizes"] = sizes

    # 6. All eight features: columns multiply, training error falls, and one far-out district breaks validation.
    scaler = Standardizer().fit(x_fit)
    zf, zv, zt = (scaler.transform(x) for x in (x_fit, x_val, x_test))
    occ = NUMERIC.index("occupancy")
    multi = []
    for d in range(1, MULTI_MAX_DEGREE + 1):
        pf, pv = poly_features_multi(zf, d), poly_features_multi(zv, d)
        theta = least_squares(pf, y_fit)
        yv = predict(theta, pv)
        err = (yv - y_val).abs().flatten() * PRICE_UNIT
        w = int(err.argmax())
        typical = err.median()
        multi.append({"degree": d, "columns": n_poly_columns(len(NUMERIC), d), "fit_rmse": rmse(predict(theta, pf), y_fit),
                      "val_rmse": rmse(yv, y_val), "val_median_abs_error": float(typical),
                      "val_rmse_without_worst": rmse(torch.cat([yv[:w], yv[w + 1:]]), torch.cat([y_val[:w], y_val[w + 1:]])),
                      "worst": {"index": w, "pred": float(yv[w]) * PRICE_UNIT, "true": float(y_val[w]) * PRICE_UNIT,
                                "occupancy": float(x_val[w, occ]), "occupancy_z": float(zv[w, occ])}})
        if d == 1:
            line8 = theta
    res["multi"] = multi
    res["multi_fit_ranges"] = {"occupancy_max": float(x_fit[:, occ].max()), "occupancy_z_max": float(zf[:, occ].max())}
    res["multi_line_test_rmse"] = rmse(predict(line8, zt), y_test)

    # 7. scikit-learn does the same thing.
    try:
        from sklearn.linear_model import LinearRegression as SkLinear
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler
        from sklearn.pipeline import make_pipeline
        sk = make_pipeline(StandardScaler(), PolynomialFeatures(best, include_bias=False), SkLinear())
        sk.fit(lat_fit.numpy(), y_fit.numpy().ravel())
        diff = np.abs(sk.predict(lat_val.numpy()) - f_best(lat_val).flatten().numpy()).max() * PRICE_UNIT
        pf2 = PolynomialFeatures(2, include_bias=False).fit_transform(zf.numpy())
        res["sklearn"] = {"max_pred_diff_usd": float(diff),
                          "multi_columns_match": bool(np.allclose(pf2, poly_features_multi(zf, 2).numpy()))}
    except ImportError:
        res["sklearn"] = None

    # Save: the chosen latitude model (with its scaler) and the degree-3 model trained by gradient descent.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    s = Standardizer().fit(lat_fit)
    theta = least_squares(poly_features(s.transform(lat_fit), best), y_fit)
    torch.save({"state_dict": to_model(theta).state_dict(), "degree": best, "mean": s.mean, "std": s.std},
               MODELS_DIR / f"latitude_degree_{best}.pt")
    torch.save({"state_dict": gd3.cpu().state_dict(), "degree": 3, "mean": s.mean, "std": s.std,
                "n_params": count_parameters(gd3)}, MODELS_DIR / "gd_degree_3.pt")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **hist)
    print(f"best degree (validation): {best}; test RMSE {res['chosen']['test_rmse']:,.0f} $ "
          f"(straight line {res['line']['test_rmse']:,.0f} $)")
    print(f"Wrote {RESULTS_PATH} and {HISTORY_PATH}")


if __name__ == "__main__":
    main()
