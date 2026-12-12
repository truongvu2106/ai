"""Every experiment of the lesson in one run.

    python -m src.train

Same districts as the regression lessons, new questions:
  1. yes/no: is the median house value above $200,000? (income, then income + house age)
  2. how good is "good"? the majority-class baseline, the confusion matrix, a rare question (> $400,000)
  3. where regression on 0/1 labels breaks: scores outside [0, 1], "too correct" districts, masked price bands
  4. why we cannot train accuracy directly: on 20 districts it is a staircase
  5. the test set, once

Writes outputs/results.json, outputs/history.npz and outputs/models/*.pt.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .config import (BAND_NAMES, BANDS, FEATURES_1D, FEATURES_2D, GD_LR, GD_STEPS, HISTORY_PATH, MODELS_DIR,
                     N_SMALL, OUTPUT_DIR, RARE_THRESHOLD, RESULTS_PATH, SMALL_SEED, THRESHOLD, get_device, set_seed)
from .data import band_label, binary_label, load_split
from .models import (Standardizer, accuracy, confusion, least_squares, majority_class, predict_binary,
                     predict_class, raw_line, scores, train_scores)


def fit_binary(x_fit, y_fit, device):
    scaler = Standardizer().fit(x_fit)
    z = scaler.transform(x_fit)
    model = train_scores(z, torch.tensor(y_fit), device, GD_STEPS, GD_LR)
    check = least_squares(z, torch.tensor(y_fit))
    gap = float((model.weight - check.weight).abs().max().item())
    return model, scaler, gap


def report(pred, label) -> dict:
    return {"acc": accuracy(pred, label), **confusion(pred, label)}


def main() -> None:
    set_seed()
    torch.set_num_threads(1)
    device = get_device(verbose=True)
    d = load_split()
    (x_fit, p_fit), (x_val, p_val), (x_test, p_test), (x_train, p_train) = d["fit"], d["val"], d["test"], d["train"]
    print(f"fit {len(x_fit)} districts, validation {len(x_val)}, test {len(x_test)}")
    y_fit, y_val, y_test, y_train = (binary_label(p, THRESHOLD) for p in (p_fit, p_val, p_test, p_train))
    res: dict = {"threshold": THRESHOLD, "rare_threshold": RARE_THRESHOLD, "gd": {"steps": GD_STEPS, "lr": GD_LR}}
    hist: dict[str, np.ndarray] = {}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    res["data"] = {"n_fit": len(x_fit), "n_val": len(x_val), "n_test": len(x_test),
                   "pos_fit": int(y_fit.sum()), "pos_share_fit": float(y_fit.mean()),
                   "pos_val": int(y_val.sum()), "pos_share_val": float(y_val.mean()),
                   "income_max": float(x_fit["income"].max()), "house_age_max": float(x_fit["house_age"].max())}

    # 1. Baseline: always the most common answer of the fitting set.
    maj = majority_class(y_fit)
    res["baseline"] = {"answer": maj, "val": report(np.full(len(y_val), maj), y_val)}

    # 2. One feature: income. Score s = w·income + b, "yes" when s > 0.5.
    xf1, xv1 = x_fit[list(FEATURES_1D)].to_numpy(), x_val[list(FEATURES_1D)].to_numpy()
    m1, sc1, gap1 = fit_binary(xf1, y_fit, device)
    s_fit, s_val = scores(m1, sc1.transform(xf1)), scores(m1, sc1.transform(xv1))
    (w1,), b1 = raw_line(m1, sc1)
    cut_income = (0.5 - b1) / w1
    grid = np.round(np.arange(0.5, 15.0001, 0.01), 2)
    acc_grid = [accuracy((xf1[:, 0] > g).astype(int), y_fit) for g in grid]
    best_cut = float(grid[int(np.argmax(acc_grid))])
    res["one_feature"] = {
        "w": float(w1), "b": b1, "cut_income": float(cut_income), "gd_vs_lstsq_max_diff": gap1,
        "val": report(predict_binary(s_val), y_val),
        "score_at": {"0.5": float(w1 * 0.5 + b1), "15": float(w1 * 15 + b1)},
        "val_score_min": float(s_val.min()), "val_score_max": float(s_val.max()),
        "val_above_1": int((s_val > 1).sum()), "val_below_0": int((s_val < 0).sum()),
        "best_cut_fit": best_cut, "best_cut_val_acc": accuracy((xv1[:, 0] > best_cut).astype(int), y_val),
    }
    torch.save({"state_dict": m1.state_dict(), "mean": sc1.mean, "std": sc1.std, "features": FEATURES_1D},
               MODELS_DIR / "income_only.pt")

    # 3. "Too correct": districts already on the right side with a score above 1 still pay squared error.
    sq = (s_fit - y_fit) ** 2
    too = (s_fit > 1) & (y_fit == 1)
    keep = ~too
    m1b, sc1b, _ = fit_binary(xf1[keep], y_fit[keep], device)
    (w1b,), b1b = raw_line(m1b, sc1b)
    res["too_correct"] = {
        "n": int(too.sum()), "share_of_districts": float(too.mean()), "share_of_loss": float(sq[too].sum() / sq.sum()),
        "income_min": float(xf1[too, 0].min()),
        "without": {"w": float(w1b), "b": b1b, "cut_income": float((0.5 - b1b) / w1b),
                    "val": report(predict_binary(scores(m1b, sc1b.transform(xv1))), y_val)},
    }

    # 4. Two features: income and house age. The decision boundary is a straight line.
    xf2, xv2 = x_fit[list(FEATURES_2D)].to_numpy(), x_val[list(FEATURES_2D)].to_numpy()
    m2, sc2, gap2 = fit_binary(xf2, y_fit, device)
    w2, b2 = raw_line(m2, sc2)
    res["two_features"] = {"w": [float(v) for v in w2], "b": b2, "gd_vs_lstsq_max_diff": gap2,
                           "val": report(predict_binary(scores(m2, sc2.transform(xv2))), y_val)}
    torch.save({"state_dict": m2.state_dict(), "mean": sc2.mean, "std": sc2.std, "features": FEATURES_2D},
               MODELS_DIR / "income_age.pt")

    # 5. A rare question: above $400,000? "Always no" looks excellent.
    r_fit, r_val = binary_label(p_fit, RARE_THRESHOLD), binary_label(p_val, RARE_THRESHOLD)
    mr, scr, _ = fit_binary(xf2, r_fit, device)
    pr = predict_binary(scores(mr, scr.transform(xv2)))
    res["rare"] = {"pos_share_val": float(r_val.mean()), "pos_val": int(r_val.sum()),
                   "always_no": report(np.zeros(len(r_val), dtype=int), r_val), "model": report(pr, r_val)}

    # 6. Four price bands: one score per band (one-hot targets), predict the largest score.
    c_fit, c_val = band_label(p_fit), band_label(p_val)
    zb = sc1.transform(xf1)
    mb = train_scores(zb, torch.eye(len(BANDS) + 1, dtype=torch.float64)[c_fit], device, GD_STEPS, GD_LR)
    sb_val = scores(mb, sc1.transform(xv1))
    pb = predict_class(sb_val)
    curve_x = np.linspace(0.5, 15.0, 146)
    res["bands"] = {"names": list(BAND_NAMES), "edges": list(BANDS),
                    "share_fit": [float(v) for v in np.bincount(c_fit, minlength=4) / len(c_fit)],
                    "true_val": [int(v) for v in np.bincount(c_val, minlength=4)],
                    "pred_val": [int(v) for v in np.bincount(pb, minlength=4)],
                    "acc": accuracy(pb, c_val), "majority_acc": float(np.bincount(c_val).max() / len(c_val))}
    hist["band_curve_x"] = curve_x
    hist["band_curve_scores"] = scores(mb, sc1.transform(curve_x[:, None]))
    try:   # a preview of the next lesson's model (scikit-learn), on the same input
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(max_iter=2000).fit(xf1, c_fit)
        pl = lr.predict(xv1)
        res["bands"]["logistic_pred_val"] = [int(v) for v in np.bincount(pl, minlength=4)]
        res["bands"]["logistic_acc"] = accuracy(pl, c_val)
    except ImportError:
        res["bands"]["logistic_pred_val"] = None

    # 7. Accuracy is a staircase: 20 districts, slide the bias b of the income model, keep w.
    rng = np.random.default_rng(SMALL_SEED)
    small = rng.choice(len(x_fit), N_SMALL, replace=False)
    xs, ys = xf1[small, 0], y_fit[small]
    bs = np.linspace(b1 - 0.6, b1 + 0.6, 601)
    acc_b = np.array([accuracy(((w1 * xs + b) > 0.5).astype(int), ys) for b in bs])
    mse_b = np.array([float((((w1 * xs + b) - ys) ** 2).mean()) for b in bs])
    res["staircase"] = {"n": N_SMALL, "indices": [int(i) for i in small], "distinct_acc": int(len(np.unique(acc_b))),
                        "b_fitted": b1, "flat_share": float((np.diff(acc_b) == 0).mean())}
    hist.update(small_income=xs, small_label=ys, stair_b=bs, stair_acc=acc_b, stair_mse=mse_b)

    # 8. Test set, once: the income + house age model, refit on all training districts.
    xt2, xtr2 = x_test[list(FEATURES_2D)].to_numpy(), x_train[list(FEATURES_2D)].to_numpy()
    mf, scf, _ = fit_binary(xtr2, y_train, device)
    maj_train = majority_class(y_train)
    res["test"] = {"baseline": report(np.full(len(y_test), maj_train), y_test),
                   "final": report(predict_binary(scores(mf, scf.transform(xt2))), y_test)}

    # 9. Scatter samples for the video (seeded), so the animation shows real districts.
    pick = np.random.default_rng(1).choice(len(x_fit), 1200, replace=False)
    hist.update(scatter_income=xf1[pick, 0], scatter_age=xf2[pick, 1], scatter_label=y_fit[pick],
                scatter_score=s_fit[pick], scatter_band=c_fit[pick], scatter_too=too[pick].astype(np.int64))

    OUTPUT_DIR.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **hist)
    print(json.dumps({k: res[k] for k in ("baseline", "one_feature", "two_features")}, indent=1))
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
