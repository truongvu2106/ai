"""Every experiment of the lesson in one run.

    python -m src.train

Same districts and the same questions as the Classification lesson. New model: logistic regression.
  1. one feature (income): logit, sigmoid, probability, odds; checked against scikit-learn
  2. how good are the probabilities? log loss vs the base rate, and a reliability diagram
  3. why cross-entropy and not MSE on the sigmoid: the same bad start, two losses
  4. the three cracks of the Classification lesson, revisited: scores in [0, 1], "too correct" districts, masked bands (softmax)
  5. a rare question: the probability stays, the threshold is a choice
  6. the test set, once

Writes outputs/results.json, outputs/history.npz and outputs/models/*.pt.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .config import (BAND_NAMES, BANDS, CALIB_BINS, FEATURES_1D, FEATURES_2D, GD_LR, GD_STEPS, HISTORY_PATH,
                     LOW_CUT, MODELS_DIR, MSE_LR, OUTPUT_DIR, RARE_THRESHOLD, RESULTS_PATH, THRESHOLD, get_device,
                     set_seed)
from .data import band_label, binary_label, load_split
from .models import (Standardizer, accuracy, calibration, confusion, log_loss, logits, predict, predict_proba, raw_line, sigmoid,
                     softmax, train_logistic, train_mse_score, train_sigmoid_mse, train_softmax)

BAD_START = (-4.0, 0.0)    # a confidently wrong start: on standardized income, "richer means cheaper"
RACE_STEPS = 300


def fit_logistic(x_fit, y_fit, device, record=None):
    scaler = Standardizer().fit(x_fit)
    model = train_logistic(scaler.transform(x_fit), torch.tensor(y_fit), device, GD_STEPS, GD_LR, record=record)
    return model, scaler


def prob(model, scaler, x):
    return predict_proba(model, scaler.transform(x))


def report(p, label, cut=0.5) -> dict:
    pred = predict(p, cut)
    return {"acc": accuracy(pred, label), "log_loss": log_loss(p, label), **confusion(pred, label)}


def sklearn_gap(x_fit, y_fit, w_raw, b_raw):
    """Same model, fitted by scikit-learn without regularization: a check for our loop."""
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        return None
    for kwargs in ({"alpha": 0.0}, {"penalty": None}):     # the spelling depends on the version
        try:
            sk = LogisticRegression(max_iter=5000, tol=1e-10, **kwargs).fit(x_fit, y_fit)
            break
        except (TypeError, ValueError):
            continue
    else:
        return None
    return float(max(np.abs(sk.coef_[0] - w_raw).max(), abs(sk.intercept_[0] - b_raw)))


def main() -> None:
    set_seed()
    torch.set_num_threads(1)
    device = get_device(verbose=True)
    d = load_split()
    (x_fit, p_fit), (x_val, p_val), (x_test, p_test), (x_train, p_train) = d["fit"], d["val"], d["test"], d["train"]
    print(f"fit {len(x_fit)} districts, validation {len(x_val)}, test {len(x_test)}")
    y_fit, y_val, y_test, y_train = (binary_label(p, THRESHOLD) for p in (p_fit, p_val, p_test, p_train))
    res: dict = {"threshold": THRESHOLD, "rare_threshold": RARE_THRESHOLD,
                 "gd": {"steps": GD_STEPS, "lr": GD_LR, "mse_lr": MSE_LR}}
    hist: dict[str, np.ndarray] = {}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    xf1, xv1 = x_fit[list(FEATURES_1D)].to_numpy(), x_val[list(FEATURES_1D)].to_numpy()
    xf2, xv2 = x_fit[list(FEATURES_2D)].to_numpy(), x_val[list(FEATURES_2D)].to_numpy()

    res["data"] = {"n_fit": len(x_fit), "n_val": len(x_val), "n_test": len(x_test),
                   "pos_fit": int(y_fit.sum()), "pos_share_fit": float(y_fit.mean()),
                   "pos_val": int(y_val.sum()), "pos_share_val": float(y_val.mean())}

    # 0. Baselines: always "no" (accuracy), and always the base rate as a probability (log loss).
    base_rate = float(y_fit.mean())
    res["baseline"] = {"base_rate": base_rate, "val": report(np.full(len(y_val), base_rate), y_val)}

    # 1. One feature: z = w·income + b, p = sigmoid(z), trained with cross-entropy.
    curve: list[float] = []
    m1, sc1 = fit_logistic(xf1, y_fit, device, record=curve)
    (w1,), b1 = raw_line(m1, sc1)
    p_val1 = prob(m1, sc1, xv1)
    p_fit1 = prob(m1, sc1, xf1)
    incomes = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 15.0)
    res["one_feature"] = {
        "w": float(w1), "b": b1, "cut_income": float(-b1 / w1), "odds_ratio": float(np.exp(w1)),
        "slope_at_half": float(w1 / 4), "sklearn_max_diff": sklearn_gap(xf1, y_fit, np.array([w1]), b1),
        "loss_start": curve[0], "loss_end": curve[-1],
        "p_at": {f"{v:g}": float(sigmoid(w1 * v + b1)) for v in incomes},
        "odds_at": {f"{v:g}": float(np.exp(w1 * v + b1)) for v in incomes},
        "val": report(p_val1, y_val), "val_p_min": float(p_val1.min()), "val_p_max": float(p_val1.max()),
    }
    hist["loss_curve"] = np.array(curve)
    torch.save({"state_dict": m1.state_dict(), "mean": sc1.mean, "std": sc1.std, "features": FEATURES_1D},
               MODELS_DIR / "logistic_income.pt")

    # 1b. The Classification lesson's model on the same question, for comparison.
    zf1 = sc1.transform(xf1)
    mm = train_mse_score(zf1, torch.tensor(y_fit), device, 1000, MSE_LR)
    s_fit, s_val = logits(mm, zf1), logits(mm, sc1.transform(xv1))
    (wm,), bm = raw_line(mm, sc1)
    grid = np.round(np.arange(0.5, 15.0001, 0.01), 2)     # the best single income cut, found by brute force
    best_cut = float(grid[int(np.argmax([accuracy((xf1[:, 0] > g).astype(int), y_fit) for g in grid]))])
    res["mse_model"] = {"best_cut_fit": best_cut,"w": float(wm), "b": bm, "cut_income": float((0.5 - bm) / wm),
                        "val_acc": accuracy(predict(s_val), y_val), "val_above_1": int((s_val > 1).sum()),
                        "val_below_0": int((s_val < 0).sum()), "score_at_15": float(wm * 15 + bm)}

    # 2. Are the probabilities honest? Reliability diagram on validation.
    rows, ece = calibration(p_val1, y_val, CALIB_BINS)
    res["calibration"] = {"bins": rows, "ece": ece}

    # 3. Cross-entropy vs MSE on the sigmoid, from the same confidently wrong start.
    race = {}
    zv1 = sc1.transform(xv1).numpy()[:, 0]
    for name, trainer in (("bce", train_logistic), ("mse", train_sigmoid_mse)):
        rec: list[float] = []
        tr: list[list[float]] = []
        trainer(zf1, torch.tensor(y_fit), device, RACE_STEPS, GD_LR, init=BAD_START, record=rec, trace=tr)
        acc = np.array([accuracy(predict(sigmoid(w * zv1 + b)), y_val) for w, b in tr])   # validation, before each step
        race[name] = {"acc_at": {str(k): float(acc[k]) for k in (0, 25, 50, 100, 200, RACE_STEPS - 1)},
                      "first_step_above_70": int(np.argmax(acc > 0.7)), "final_acc": float(acc[-1])}
        hist[f"race_{name}_loss"], hist[f"race_{name}_acc"] = np.array(rec), acc
    zz = np.linspace(-6, 6, 241)
    pz = sigmoid(zz)
    hist.update(grad_z=zz, grad_bce=pz - 1.0, grad_mse=2 * (pz - 1.0) * pz * (1 - pz))   # d loss / dz for y = 1
    race.update(start=list(BAD_START), steps=RACE_STEPS,
                grad_at_minus5={"bce": float(sigmoid(-5) - 1), "mse": float(2 * (sigmoid(-5) - 1) * sigmoid(-5) * (1 - sigmoid(-5)))})
    res["race"] = race

    # 4. Crack two revisited: the 436 "too correct" districts of the Classification lesson.
    too = (s_fit > 1) & (y_fit == 1)
    ce = -(y_fit * np.log(p_fit1) + (1 - y_fit) * np.log(1 - p_fit1))
    se = (s_fit - y_fit) ** 2
    keep = ~too
    mk, sck = fit_logistic(xf1[keep], y_fit[keep], device)
    scm = Standardizer().fit(xf1[keep])     # the Classification lesson's experiment, for comparison
    mmk = train_mse_score(scm.transform(xf1[keep]), torch.tensor(y_fit[keep]), device, 1000, MSE_LR)
    (wmk,), bmk = raw_line(mmk, scm)
    (wk,), bk = raw_line(mk, sck)
    res["too_correct"] = {
        "n": int(too.sum()), "share_of_districts": float(too.mean()),
        "mean_p": float(p_fit1[too].mean()), "share_of_ce": float(ce[too].sum() / ce.sum()),
        "share_of_mse": float(se[too].sum() / se.sum()),
        "without": {"cut_income": float(-bk / wk), "val": report(prob(mk, sck, xv1), y_val)},
        "mse_without_cut": float((0.5 - bmk) / wmk),
    }

    # 5. Two features: income and house age. Still a straight boundary, now with odds per feature.
    m2, sc2 = fit_logistic(xf2, y_fit, device)
    w2, b2 = raw_line(m2, sc2)
    res["two_features"] = {"w": [float(v) for v in w2], "b": b2, "odds_ratio": [float(np.exp(v)) for v in w2],
                           "cut_income_age0": float(-b2 / w2[0]), "cut_income_age52": float(-(b2 + 52 * w2[1]) / w2[0]),
                           "sklearn_max_diff": sklearn_gap(xf2, y_fit, w2, b2),
                           "val": report(prob(m2, sc2, xv2), y_val)}
    torch.save({"state_dict": m2.state_dict(), "mean": sc2.mean, "std": sc2.std, "features": FEATURES_2D},
               MODELS_DIR / "logistic_income_age.pt")

    # 6. A rare question: above $400,000? Same probability model, two thresholds.
    r_fit, r_val = binary_label(p_fit, RARE_THRESHOLD), binary_label(p_val, RARE_THRESHOLD)
    mr, scr = fit_logistic(xf2, r_fit, device)
    pr = prob(mr, scr, xv2)
    hist.update(rare_p_val=pr, rare_label_val=r_val)
    res["rare"] = {"pos_val": int(r_val.sum()), "pos_share_val": float(r_val.mean()), "mean_p_val": float(pr.mean()),
                   "low_cut": LOW_CUT, "always_no_acc": float(1 - r_val.mean()),
                   "cut_05": report(pr, r_val, 0.5), "cut_low": report(pr, r_val, LOW_CUT)}

    # 7. Crack three revisited: four price bands, softmax + cross-entropy.
    c_fit, c_val = band_label(p_fit), band_label(p_val)
    ms = train_softmax(zf1, torch.tensor(c_fit), len(BANDS) + 1, device, GD_STEPS, GD_LR)
    ps = softmax(logits(ms, sc1.transform(xv1)))
    pb = ps.argmax(axis=1)
    mm4 = train_mse_score(zf1, torch.eye(len(BANDS) + 1, dtype=torch.float64)[c_fit], device, 1000, MSE_LR)
    pm = logits(mm4, sc1.transform(xv1)).argmax(axis=1)     # the Classification lesson's masked model
    curve_x = np.linspace(0.5, 15.0, 146)
    examples = (2.0, 4.0, 7.0)
    res["bands"] = {"names": list(BAND_NAMES), "edges": list(BANDS),
                    "true_val": [int(v) for v in np.bincount(c_val, minlength=4)],
                    "pred_val": [int(v) for v in np.bincount(pb, minlength=4)],
                    "acc": accuracy(pb, c_val), "majority_acc": float(np.bincount(c_val).max() / len(c_val)),
                    "mse_pred_val": [int(v) for v in np.bincount(pm, minlength=4)], "mse_acc": accuracy(pm, c_val),
                    "examples": {f"{v:g}": [float(q) for q in softmax(logits(ms, sc1.transform(np.array([[v]]))))[0]]
                                 for v in examples}}
    hist["band_curve_x"] = curve_x
    hist["band_curve_p"] = softmax(logits(ms, sc1.transform(curve_x[:, None])))
    torch.save({"state_dict": ms.state_dict(), "mean": sc1.mean, "std": sc1.std, "features": FEATURES_1D},
               MODELS_DIR / "softmax_bands.pt")

    # 8. Test set, once: the income + house age model, refit on all training districts.
    xt2, xtr2 = x_test[list(FEATURES_2D)].to_numpy(), x_train[list(FEATURES_2D)].to_numpy()
    mf, scf = fit_logistic(xtr2, y_train, device)
    zt = scf.transform(xtr2)
    mse_t = train_mse_score(zt, torch.tensor(y_train), device, 1000, MSE_LR)   # the Classification lesson's model
    res["test"] = {"baseline": report(np.full(len(y_test), float(y_train.mean())), y_test),
                   "final": report(prob(mf, scf, xt2), y_test),
                   "mse_acc": accuracy(predict(logits(mse_t, scf.transform(xt2))), y_test)}

    # 9. Scatter samples for the video (the same seeded 1,200 districts as the Classification lesson).
    pick = np.random.default_rng(1).choice(len(x_fit), 1200, replace=False)
    hist.update(val_p=p_val1, val_label=y_val)
    hist.update(scatter_income=xf1[pick, 0], scatter_age=xf2[pick, 1], scatter_label=y_fit[pick],
                scatter_p=p_fit1[pick], scatter_score=s_fit[pick], scatter_too=too[pick].astype(np.int64),
                scatter_band=c_fit[pick])

    OUTPUT_DIR.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **hist)
    print(json.dumps({k: res[k] for k in ("baseline", "one_feature", "race", "too_correct", "rare", "test")}, indent=1))
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
