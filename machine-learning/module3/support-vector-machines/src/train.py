"""Every experiment of the lesson in one run (about five minutes on four CPU cores).

    python -m src.train

Same districts and the same question as the previous lessons: is the median house value above $200,000?
New model: Support Vector Machines (src/models.py), checked against scikit-learn.
  1. thirty districts, many separating lines, one widest street
  2. is the widest street a better guess? the same comparison on hundreds of random samples
  3. which districts hold the street up? remove the others, remove one support vector
  4. no line separates: C and the soft margin
  5. hinge loss next to log loss; a linear SVM next to logistic regression
  6. the kernel trick, with numbers
  7. the map: C and gamma, decision regions, support vectors
  8. all four features, raw and standardized
  9. what training costs
 10. the test set, once

Writes outputs/results.json, outputs/history.npz and outputs/models/svm.pt.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .config import (ALL_C, ALL_GAMMA, CHEAP, EARLIER, EXPENSIVE, FEATURE_NAMES, FEATURES, GD_LR, GD_STEPS, GRID, HISTORY_PATH,
                     INCOME_AGE, LAT_LON, MAP_C, MAP_GAMMA, MODELS_DIR, RAW_GAMMA, RESULTS_PATH, SEED, SEPARATORS, SMALL_MARGIN,
                     SMALL_N, SMALL_TILT, SMALL_TRIALS, SOFT_C, SOFT_N, THRESHOLD, WORKERS, set_seed)
from .data import binary_label, load_split
from .models import (KernelSVM, Standardizer, accuracy, linear_predict, perceptron_line, train_linear_svm, train_logistic)


def one_thread():
    torch.set_num_threads(1)


def fit_job(job: dict) -> dict:
    """Fit one SVM in its own process."""
    start = time.perf_counter()
    m = KernelSVM(**job["svm"]).fit(job["z"], job["y"])
    return {"name": job["name"], "model": m, "seconds": time.perf_counter() - start}


def separable_sample(seed, pool, z, y):
    """SMALL_N districts drawn at random from the pool; None when no line separates them (or one class is tiny)."""
    i = np.random.default_rng(seed).choice(pool, SMALL_N, replace=False)
    if not SMALL_N // 3 <= y[i].sum() <= SMALL_N - SMALL_N // 3:
        return None
    if perceptron_line(z[i], y[i], np.random.default_rng(0)) is None:
        return None
    return i


def hard_margin(z, y, **kw) -> KernelSVM:
    """No mistakes allowed: a C so large that crossing the street is never worth it."""
    return KernelSVM(C=1e5, kernel="linear", tol=1e-6, **kw).fit(z, y, max_iter=200_000)


def trial_job(args) -> dict | None:
    """One random sample: the widest street against other separating lines, judged on unseen districts."""
    seed, pool, z, y, z_new, y_new = args
    i = separable_sample(seed, pool, z, y)
    if i is None:
        return None
    m = hard_margin(z[i], y[i])
    if accuracy(m.predict(z[i]), y[i]) < 1:
        return None
    rng = np.random.default_rng(seed)
    lines = [ln for ln in (perceptron_line(z[i], y[i], rng) for _ in range(SEPARATORS)) if ln is not None]
    acc = [accuracy(z_new @ w + b > 0, y_new) for w, b in lines]
    return {"seed": seed, "svm": accuracy(m.predict(z_new), y_new), "lines_mean": float(np.mean(acc)), "lines_min": float(np.min(acc)),
            "lines_max": float(np.max(acc)), "width": m.street_width, "tilt": float((m.w[1] / m.w[0]).abs()),
            "n_sv": len(m.support), "rows": i, "lines": lines}


def grid_points(lo, hi, n=GRID):
    a, b = np.linspace(lo[0], hi[0], n), np.linspace(hi[1], lo[1], n)          # row 0 is the top (north)
    aa, bb = np.meshgrid(a, b)
    return np.column_stack([bb.ravel(), aa.ravel()])                            # (latitude, longitude)


def small_example(res, hist, xf, yf, pf, xv, yv, pv, pool_exec):
    """Parts 1-3: thirty districts, income and house age."""
    ia_f, ia_v = xf[:, INCOME_AGE], xv[:, INCOME_AGE]
    sc = Standardizer().fit(ia_f)
    zf, zv = sc.transform(ia_f).numpy(), sc.transform(ia_v).numpy()
    clear = lambda x, p: ((p < CHEAP) | (p > EXPENSIVE)) & (x[:, 0] < 9) & (x[:, 1] < 50)
    pool, new = np.flatnonzero(clear(ia_f, pf)), clear(ia_v, pv)
    runs = [r for r in pool_exec.map(trial_job, [(s, pool, zf, yf, zv[new], yv[new]) for s in range(SMALL_TRIALS)], chunksize=10) if r]
    svm, mean = np.array([r["svm"] for r in runs]), np.array([r["lines_mean"] for r in runs])
    res["trials"] = {"samples_tried": SMALL_TRIALS, "separable": len(runs), "lines_per_sample": SEPARATORS, "n_new": int(new.sum()),
                     "svm_mean": float(svm.mean()), "lines_mean": float(mean.mean()), "svm_beats_mean_line": float((svm > mean).mean()),
                     "svm_std": float(svm.std()), "lines_worst_mean": float(np.mean([r["lines_min"] for r in runs]))}
    hist["trials_svm"], hist["trials_lines"] = svm, mean

    # The picture: the first sample with a street wide enough to see and tilted, held up by exactly three districts.
    r = next(r for r in runs if r["width"] >= SMALL_MARGIN and r["tilt"] >= SMALL_TILT and r["n_sv"] == 3)
    i = r["rows"]
    z, y = zf[i], yf[i]
    m = hard_margin(z, y)
    only = hard_margin(z[m.support], y[m.support])                              # keep three districts, drop the rest
    lost = []
    for s in m.support.tolist():                                                # remove one support vector at a time
        keep = np.arange(len(z)) != s
        a = hard_margin(z[keep], y[keep])
        lost.append({"removed": s, "w": a.w.tolist(), "b": a.b, "width": a.street_width})
    others = [k for k in range(len(z)) if k not in set(m.support.tolist())]
    shift = max(float((hard_margin(np.delete(z, k, 0), np.delete(y, k)).w - m.w).norm()) for k in others)
    res["small"] = {"seed": r["seed"], "n": SMALL_N, "x": ia_f[i].tolist(), "z": z.tolist(), "label": y.tolist(), "price": pf[i].tolist(),
                    "w": m.w.tolist(), "b": m.b, "width": m.street_width, "support": m.support.tolist(), "alpha": m.alpha[m.support].tolist(),
                    "scores": m.score(z).tolist(), "lines": [[*w.tolist(), float(b)] for w, b in r["lines"][:12]],
                    "lines_width": [2 * float(np.min(np.abs(z @ w + b)) / np.linalg.norm(w)) for w, b in r["lines"]],
                    "svm_new": r["svm"], "lines_new_mean": r["lines_mean"], "lines_new_min": r["lines_min"], "lines_new_max": r["lines_max"],
                    "only_sv": {"w": only.w.tolist(), "b": only.b, "width": only.street_width}, "remove_one_sv": lost,
                    "largest_change_removing_another": shift, "mean": sc.mean.tolist(), "std": sc.std.tolist()}

    # 4. Ordinary districts: no line separates them, so mistakes get a price, C.
    i = np.random.default_rng(SEED).choice(np.flatnonzero((ia_f[:, 0] < 9) & (ia_f[:, 1] < 50)), SOFT_N, replace=False)
    z, y = zf[i], yf[i]
    rows = []
    for C in SOFT_C:
        m = KernelSVM(C=C, kernel="linear", tol=1e-5).fit(z, y)
        s = m.score(z).numpy() * (2 * y - 1)
        rows.append({"C": C, "w": m.w.tolist(), "b": m.b, "width": m.street_width, "n_sv": len(m.support), "support": m.support.tolist(),
                     "inside_or_wrong": int((s < 1 - 1e-3).sum()), "wrong": int((s < 0).sum()), "slack": float(np.maximum(0, 1 - s).sum()),
                     "val_acc": accuracy(m.predict(zv), yv)})
    res["soft"] = {"n": SOFT_N, "z": z.tolist(), "label": y.tolist(), "rows": rows}


def kernel_numbers() -> dict:
    """The kernel trick with two small vectors: the square of a dot product IS a dot product in three dimensions."""
    a, b = np.array([1.0, 2.0]), np.array([3.0, 1.0])
    phi = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
    return {"a": a.tolist(), "b": b.tolist(), "dot": float(a @ b), "kernel": float((a @ b) ** 2),
            "phi_a": phi(a).tolist(), "phi_b": phi(b).tolist(), "phi_dot": float(phi(a) @ phi(b)),
            "pixels": 784, "degree": 2, "phi_dim_pixels": 784 ** 2}


def main() -> None:
    set_seed()
    began = time.perf_counter()
    d = load_split()
    (x_fit, p_fit), (x_val, p_val), (x_test, p_test), (x_train, p_train) = d["fit"], d["val"], d["test"], d["train"]
    print(f"fit {len(x_fit)} districts, validation {len(x_val)}, test {len(x_test)}")
    xf, xv, xt, xtr = (x[list(FEATURES)].to_numpy(copy=True) for x in (x_fit, x_val, x_test, x_train))
    yf, yv, yt, ytr = (binary_label(p, THRESHOLD) for p in (p_fit, p_val, p_test, p_train))
    sc, scm = Standardizer().fit(xf), Standardizer().fit(xf[:, LAT_LON])
    zf, zv = sc.transform(xf), sc.transform(xv)
    mf, mv = scm.transform(xf[:, LAT_LON]), scm.transform(xv[:, LAT_LON])
    rf, rv = torch.tensor(xf), torch.tensor(xv)
    res: dict = {"threshold": THRESHOLD, "features": list(FEATURES), "feature_names": list(FEATURE_NAMES), "earlier": EARLIER,
                 "data": {"n_fit": len(xf), "n_val": len(xv), "n_test": len(xt), "pos_share_fit": float(yf.mean())},
                 "baseline": {"val_acc": float(1 - yv.mean())}, "kernel_example": kernel_numbers()}
    hist: dict[str, np.ndarray] = {}

    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("spawn"), initializer=one_thread) as pool:
        small_example(res, hist, xf, yf, p_fit, xv, yv, p_val, pool)
        print(f"small example done ({time.perf_counter() - began:.0f} s)")

        def run(jobs):
            """{name: fitted}, the slow ones (large C) first."""
            jobs = sorted(jobs, key=lambda j: -j["svm"]["C"])
            return {r["name"]: r for r in pool.map(fit_job, jobs)}

        rbf = lambda name, z, y, C, g: {"name": name, "z": z, "y": y, "svm": {"C": C, "gamma": g}}
        lin = lambda name, z, y: {"name": name, "z": z, "y": y, "svm": {"C": 1.0, "kernel": "linear"}}
        fits = run([rbf(("map", C, g), mf, yf, C, g) for C in MAP_C for g in MAP_GAMMA]
                   + [rbf(("all", C, g), zf, yf, C, g) for C in ALL_C for g in ALL_GAMMA]
                   + [rbf(("raw", C, g), rf, yf, C, g) for C in ALL_C for g in RAW_GAMMA]
                   + [lin(("linear", "all"), zf, yf), lin(("linear", "map"), mf, yf)]
                   + [rbf(("size", n), mf[:n], yf[:n], 10.0, 1000.0) for n in (len(xf) // 4, len(xf) // 2)])
        print(f"validation fits done ({time.perf_counter() - began:.0f} s)")

        def table(kind, z_fit, z_val):
            rows = [{"C": k[1], "gamma": k[2], "train_acc": accuracy(f["model"].predict(z_fit), yf), "val_acc": accuracy(f["model"].predict(z_val), yv),
                     "n_sv": len(f["model"].support), "n_iter": f["model"].n_iter} for k, f in fits.items() if k[0] == kind]
            rows.sort(key=lambda r: (r["C"], r["gamma"]))
            return {"rows": rows, "best": max(rows, key=lambda r: r["val_acc"])}

        res["map"], res["all"], res["raw"] = table("map", mf, mv), table("all", zf, zv), table("raw", rf, rv)
        bm, ba = res["map"]["best"], res["all"]["best"]
        best = fits["map", bm["C"], bm["gamma"]]["model"]

        # 9-10. Keep only the support vectors and refit; then the final models on all training districts.
        scm_t, sc_t = Standardizer().fit(xtr[:, LAT_LON]), Standardizer().fit(xtr)
        late = run([rbf("only_sv", mf[best.support], yf[best.support.numpy()], bm["C"], bm["gamma"]),
                    rbf("test_map", scm_t.transform(xtr[:, LAT_LON]), ytr, bm["C"], bm["gamma"]),
                    rbf("test_all", sc_t.transform(xtr), ytr, ba["C"], ba["gamma"]), lin("test_linear", sc_t.transform(xtr), ytr)])

    # 5. The straight-line models side by side: the dual, the primal (hinge loss, gradient descent), logistic regression.
    line, line_map = fits["linear", "all"]["model"], fits["linear", "map"]["model"]
    primal, logi, logi_map = train_linear_svm(zf, yf), train_logistic(zf, yf, GD_STEPS, GD_LR), train_logistic(mf, yf, GD_STEPS, GD_LR)
    pv = line.predict(zv)
    res["linear"] = {"val_acc": accuracy(pv, yv), "n_sv": len(line.support), "w": line.w.tolist(), "b": line.b, "width": line.street_width,
                     "primal_w": primal.weight[0].tolist(), "primal_b": primal.bias.item(), "primal_agree_val": accuracy(linear_predict(primal, zv), pv),
                     "logistic_val": accuracy(linear_predict(logi, zv), yv), "logistic_agree_val": accuracy(linear_predict(logi, zv), pv),
                     "map_val": accuracy(line_map.predict(mv), yv), "map_logistic_val": accuracy(linear_predict(logi_map, mv), yv)}

    # 7. Pictures of the map.
    ll = xf[:, LAT_LON]
    lo, hi = (float(ll[:, 1].min()) - 0.2, float(ll[:, 0].min()) - 0.2), (float(ll[:, 1].max()) + 0.2, float(ll[:, 0].max()) + 0.2)
    pts = scm.transform(grid_points(lo, hi))
    for g in MAP_GAMMA:
        hist[f"map_g{g:g}"] = fits["map", 10.0, g]["model"].predict(pts).reshape(GRID, GRID).astype(np.uint8)
    hist["map_best"] = best.predict(pts).reshape(GRID, GRID).astype(np.uint8)
    hist["map_linear"] = line_map.predict(pts).reshape(GRID, GRID).astype(np.uint8)
    hist["map_support"] = best.support.numpy()
    only = late["only_sv"]["model"]
    res["map"].update(lon=[lo[0], hi[0]], lat=[lo[1], hi[1]], picture_C=10.0,
                      only_sv={"n": len(best.support), "agree_val": accuracy(only.predict(mv), best.predict(mv)), "val_acc": accuracy(only.predict(mv), yv)})

    # 9. The cost of training: the same model on a quarter, a half and all of the districts.
    res["cost"] = [{"n": n, "n_iter": f["model"].n_iter, "row_updates": f["model"].n_iter * n, "seconds": f["seconds"]}
                   for n, f in ((len(xf) // 4, fits["size", len(xf) // 4]), (len(xf) // 2, fits["size", len(xf) // 2]), (len(xf), fits["map", 10.0, 1000.0]))]

    # 10. The test set, once.
    res["test"] = {"map_C": bm["C"], "map_gamma": bm["gamma"], "map_acc": accuracy(late["test_map"]["model"].predict(scm_t.transform(xt[:, LAT_LON])), yt),
                   "map_n_sv": len(late["test_map"]["model"].support), "n_train": len(xtr), "all_C": ba["C"], "all_gamma": ba["gamma"],
                   "all_acc": accuracy(late["test_all"]["model"].predict(sc_t.transform(xt)), yt),
                   "linear_acc": accuracy(late["test_linear"]["model"].predict(sc_t.transform(xt)), yt),
                   "logistic_acc": accuracy(linear_predict(train_logistic(sc_t.transform(xtr), ytr, GD_STEPS, GD_LR), sc_t.transform(xt)), yt),
                   "baseline_acc": float(1 - yt.mean()), "tree_acc": EARLIER["test_tree"], "knn_acc": EARLIER["test_knn"]}

    try:                                                                        # the same answers as scikit-learn?
        from sklearn.svm import SVC
        sk = SVC(C=bm["C"], gamma=bm["gamma"], cache_size=1000).fit(mf, yf)
        res["sklearn"] = {"agree_val": accuracy(sk.predict(mv), best.predict(mv)), "val_acc": accuracy(sk.predict(mv), yv),
                          "largest_score_gap": float(np.abs(sk.decision_function(mv) - best.score(mv).numpy()).max())}
    except ImportError:
        res["sklearn"] = None

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    f = late["test_map"]["model"]
    torch.save({"sv": f.sv, "coef": f.coef, "b": f.b, "C": f.C, "gamma": f.gamma, "mean": torch.tensor(scm_t.mean), "std": torch.tensor(scm_t.std),
                "features": ("latitude", "longitude")}, MODELS_DIR / "svm.pt")
    pick = np.random.default_rng(1).choice(len(xf), 1200, replace=False)        # the same seeded districts as the previous lessons
    hist.update(scatter_x=xf[pick], scatter_label=yf[pick], all_lat=xf[:, 2], all_lon=xf[:, 3], all_label=yf)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **hist)
    print(f"map: C = {bm['C']:g}, gamma = {bm['gamma']:g}, validation {bm['val_acc']:.4f}, {bm['n_sv']} support vectors, test {res['test']['map_acc']:.4f}")
    print(f"Wrote {RESULTS_PATH} ({time.perf_counter() - began:.0f} s)")


if __name__ == "__main__":
    main()
