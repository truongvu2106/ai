"""Every experiment of the lesson in one run.

    python -m src.train

Same districts and the same question as the previous lessons: is the median house value above $200,000?
New model: k-Nearest Neighbors (src/models.py), checked against scikit-learn.
  1. neighbors on the map: latitude and longitude only
  2. one district and its neighbors: how k changes the vote
  3. units decide who is near: raw features, income in dollars, standardized
  4. k from 1 to 3,001: training vs validation, decision regions
  5. variations: Manhattan distance, distance-weighted votes, probabilities
  6. the curse of dimensionality: useless features, distances that all look alike
  7. what a prediction costs
  8. the test set, once
  9. an honest check: what if there are no districts nearby?

Writes outputs/results.json, outputs/history.npz and outputs/models/knn.pt.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .config import (CONTRAST_DIMS, FEATURE_NAMES, FEATURES, GD_LR, GD_STEPS, GRID, HISTORY_PATH, INCOME_AGE, K_GRID, LAT_LON,
                     MODELS_DIR, NOISE_DIMS, RESULTS_PATH, SEED, THRESHOLD, TREE_LESSON, get_device, set_seed)
from .data import binary_label, load_split
from .models import KNNClassifier, Standardizer, accuracy, log_loss, logistic_proba, train_logistic, vote_shares


def sweep(x_fit, y_fit, x_val, y_val, device, p: float = 2.0, ks=K_GRID, train: bool = False) -> dict:
    """Validation accuracy and log loss for every k, from one neighbor search (train: also training accuracy,
    where every district is its own nearest neighbor)."""
    knn = KNNClassifier(p=p).fit(x_fit, y_fit, device)
    _, idx = knn.neighbors(x_val, k=max(ks))
    shares = vote_shares(knn.y[idx], ks)
    rows = [{"k": k, "val_acc": accuracy(s > 0.5, y_val), "log_loss": log_loss(s, y_val)} for k, s in shares.items()]
    if train:
        _, idx = knn.neighbors(x_fit, k=max(ks))
        for r, s in zip(rows, vote_shares(knn.y[idx], ks).values()):
            r["train_acc"] = accuracy(s > 0.5, y_fit)
    return {"rows": rows, "best": max(rows, key=lambda r: r["val_acc"])}      # ties: the smaller k


def fit_logistic(x_fit, y_fit, device):
    sc = Standardizer().fit(x_fit)
    return train_logistic(sc.transform(x_fit), y_fit, device, GD_STEPS, GD_LR), sc


def region_grid(predict, lo, hi, n=GRID) -> np.ndarray:
    """Predicted class on an n × n grid (rows: second feature from high to low, so row 0 is the top)."""
    a, b = np.linspace(lo[0], hi[0], n), np.linspace(hi[1], lo[1], n)
    aa, bb = np.meshgrid(a, b)
    return np.asarray(predict(np.column_stack([aa.ravel(), bb.ravel()]))).reshape(n, n).astype(np.uint8)


def knn_regions(x_fit, y_fit, ks, lo, hi, device, flip=False) -> dict[int, np.ndarray]:
    """Decision regions of a two-feature k-NN (standardized) for several k. flip: the grid is (second, first) feature."""
    sc = Standardizer().fit(x_fit)
    knn = KNNClassifier().fit(sc.transform(x_fit), y_fit, device)
    out = {}

    def shares(q):
        _, idx = knn.neighbors(sc.transform(q[:, ::-1] if flip else q), k=max(ks))
        out.update(vote_shares(knn.y[idx], ks))
        return np.zeros(len(q))

    region_grid(shares, lo, hi)
    return {k: (s > 0.5).reshape(GRID, GRID).astype(np.uint8) for k, s in out.items()}


def sklearn_check(z_fit, y_fit, z_val, k: int, ours: np.ndarray) -> dict | None:
    try:
        from sklearn.neighbors import KNeighborsClassifier
    except ImportError:
        return None
    sk = KNeighborsClassifier(n_neighbors=k).fit(z_fit, y_fit)
    return {"k": k, "agree_val": accuracy(sk.predict(z_val), ours)}


def main() -> None:
    set_seed()
    device = get_device(verbose=True)
    d = load_split()
    (x_fit, p_fit), (x_val, p_val), (x_test, p_test), (x_train, p_train) = d["fit"], d["val"], d["test"], d["train"]
    print(f"fit {len(x_fit)} districts, validation {len(x_val)}, test {len(x_test)}")
    xf, xv, xt, xtr = (x[list(FEATURES)].to_numpy(copy=True) for x in (x_fit, x_val, x_test, x_train))
    yf, yv, yt, ytr = (binary_label(p, THRESHOLD) for p in (p_fit, p_val, p_test, p_train))
    sc = Standardizer().fit(xf)
    zf, zv = sc.transform(xf), sc.transform(xv)
    res: dict = {"threshold": THRESHOLD, "features": list(FEATURES), "feature_names": list(FEATURE_NAMES),
                 "data": {"n_fit": len(xf), "n_val": len(xv), "n_test": len(xt), "pos_share_fit": float(yf.mean())},
                 "baseline": {"val_acc": float(1 - yv.mean())}, "tree_lesson": TREE_LESSON}
    hist: dict[str, np.ndarray] = {}

    # 1. The map: neighbors in the everyday sense.
    ll_f, ll_v = xf[:, LAT_LON], xv[:, LAT_LON]
    sc_ll = Standardizer().fit(ll_f)
    m = sweep(sc_ll.transform(ll_f), yf, sc_ll.transform(ll_v), yv, device, train=True)
    lg, lgs = fit_logistic(ll_f, yf, device)
    lo = (float(ll_f[:, 1].min()) - 0.2, float(ll_f[:, 0].min()) - 0.2)
    hi = (float(ll_f[:, 1].max()) + 0.2, float(ll_f[:, 0].max()) + 0.2)
    map_ks = sorted({1, m["best"]["k"], 101, 1001})
    for k, g in knn_regions(ll_f, yf, map_ks, lo, hi, device, flip=True).items():
        hist[f"map_knn_k{k}"] = g
    hist["map_logistic"] = region_grid(lambda q: logistic_proba(lg, lgs.transform(q[:, ::-1])) > 0.5, lo, hi)
    res["map"] = {"lon": [lo[0], hi[0]], "lat": [lo[1], hi[1]], "sweep": m["rows"], "best": m["best"], "region_ks": map_ks,
                  "logistic_val": accuracy(logistic_proba(lg, lgs.transform(ll_v)) > 0.5, yv)}

    # 2. One validation district on the map. Its true answer is yes and its vote flips as k grows (1: no, 5: yes by 3-2,
    #    15: a clear yes). Of all such districts, take the one whose 15 nearest sit at the most distinct places (readable picture).
    knn_ll = KNNClassifier().fit(sc_ll.transform(ll_f), yf, device)
    dist, idx = knn_ll.neighbors(sc_ll.transform(ll_v), k=60)
    dist, idx = dist.cpu().numpy(), idx.cpu().numpy()
    lab = yf[idx]
    places = np.array([len(np.unique(ll_f[j[:15]], axis=0)) for j in idx])
    ok = (yv == 1) & (lab[:, 0] == 0) & (lab[:, :5].sum(1) == 3) & (lab[:, :15].mean(1) > 0.6) & (dist[:, 0] > 0)
    i = int(np.argmax(np.where(ok, places, -1)))
    res["query"] = {"val_row": i, "candidates": int(ok.sum()), "label": int(yv[i]), "price": float(p_val[i]),
                    "z": sc_ll.transform(ll_v[i:i + 1])[0].tolist(), "latlon": ll_v[i].tolist(),
                    "neighbors": [{"z": sc_ll.transform(ll_f[j:j + 1])[0].tolist(), "label": int(yf[j]), "dist": float(dd)}
                                  for j, dd in zip(idx[i], dist[i])],
                    "votes": {str(k): int(lab[i, :k].sum()) for k in (1, 3, 5, 7, 15)}}

    # 3. Units decide who is near. The same model on the same four features, three choices of units.
    dollars = np.array([10_000.0, 1.0, 1.0, 1.0])
    scale = {"raw": sweep(xf, yf, xv, yv, device), "dollars": sweep(xf * dollars, yf, xv * dollars, yv, device),
             "standardized": sweep(zf, yf, zv, yv, device, train=True)}
    share = lambda x: (x.var(0) / x.var(0).sum()).tolist()                   # mean share of the squared distance
    res["scale"] = {**scale, "distance_share": {"raw": share(xf), "dollars": share(xf * dollars), "standardized": share(zf.numpy())},
                    "std": xf.std(0).tolist()}
    # One concrete pair of candidates: a query and its nearest neighbor before and after standardization.
    k_best = scale["standardized"]["best"]["k"]
    n_raw = KNNClassifier().fit(xf, yf, device).neighbors(xv, k=k_best)[1].cpu().numpy()
    n_std = KNNClassifier().fit(zf, yf, device).neighbors(zv, k=k_best)[1].cpu().numpy()
    res["scale"]["shared_neighbors"] = float(np.mean([len(set(a) & set(b)) / k_best for a, b in zip(n_raw, n_std)]))
    far = np.hypot(*(xf[n_raw[:, 0]] - xv)[:, 2:].T)                          # degrees between the query and its raw neighbor
    flips = (yv == yf[n_std[:, 0]]) & (yv != yf[n_raw[:, 0]]) & (xf[n_std[:, 0], 1] != xv[:, 1])
    q = int(np.argmax(np.where(flips, far, -1.0)))                           # the most striking validation district
    def km(a, b):                                                             # great-circle distance between two districts
        la, lo, lb, lp = np.radians([a[2], a[3], b[2], b[3]])
        return float(6371 * np.arccos(np.clip(np.sin(la) * np.sin(lb) + np.cos(la) * np.cos(lb) * np.cos(lo - lp), -1, 1)))

    pair = lambda j: {"x": xf[j].tolist(), "label": int(yf[j]), "price": float(p_fit[j]),
                      "raw_dist": float(np.linalg.norm(xf[j] - xv[q])), "std_dist": float((zf[j] - zv[q]).norm()),
                      "km": km(xf[j], xv[q])}
    res["scale"]["example"] = {"query": {"x": xv[q].tolist(), "label": int(yv[q]), "price": float(p_val[q])},
                               "raw_nearest": pair(n_raw[q, 0]), "std_nearest": pair(n_std[q, 0])}

    # 4. k with all four features, and the income / house age plane.
    res["k_sweep"] = scale["standardized"]["rows"]
    res["best"] = scale["standardized"]["best"]
    ia_f, ia_v = xf[:, INCOME_AGE], xv[:, INCOME_AGE]
    sc_ia = Standardizer().fit(ia_f)
    ia = sweep(sc_ia.transform(ia_f), yf, sc_ia.transform(ia_v), yv, device)
    for k, g in knn_regions(ia_f, yf, (1, 15, 101, 1001), (0.0, 0.0), (10.0, 53.0), device).items():
        hist[f"ia_knn_k{k}"] = g
    res["income_age"] = {"sweep": ia["rows"], "best": ia["best"]}

    # 5. Variations at the four standardized features.
    prob = KNNClassifier(k_best).fit(zf, yf, device).predict_proba(zv)
    wd = [{"k": k, "val_acc": accuracy((s := KNNClassifier(k, weights="distance").fit(zf, yf, device).predict_proba(zv)) > 0.5, yv),
           "log_loss": log_loss(s, yv)} for k in (5, 11, 21, 31, 51)]
    lg4, lgs4 = fit_logistic(xf, yf, device)
    p_lg = logistic_proba(lg4, lgs4.transform(xv))
    res["variants"] = {"manhattan": sweep(zf, yf, zv, yv, device, p=1.0), "distance_weights": wd,
                       "logistic_val": accuracy(p_lg > 0.5, yv), "logistic_log_loss": log_loss(p_lg, yv),
                       "log_loss_best": min(res["k_sweep"], key=lambda r: r["log_loss"])}
    res["sklearn"] = sklearn_check(zf.numpy(), yf, zv.numpy(), k_best, (prob > 0.5).astype(int))

    # Distances are not sacred: stretch the location features and measure again (a hand-made metric).
    res["stretch"] = []
    for w in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        s = torch.tensor([1.0, 1.0, w, w], dtype=torch.float64)
        res["stretch"].append({"location_weight": w, **sweep(zf * s, yf, zv * s, yv, device)["best"]})

    # Which features should measure "near"? Every subset is a different idea of similarity.
    subsets = {"latitude + longitude": (2, 3), "income + house age": (0, 1), "all four": (0, 1, 2, 3)}
    res["subsets"] = {name: sweep(zf[:, c], yf, zv[:, c], yv, device)["best"] for name, c in subsets.items()}

    # 6. The curse of dimensionality.
    rng = np.random.default_rng(SEED)
    nf, nv = rng.normal(size=(len(xf), max(NOISE_DIMS))), rng.normal(size=(len(xv), max(NOISE_DIMS)))
    res["noise"] = []
    for n_noise in NOISE_DIMS:
        a, b = np.column_stack([zf.numpy(), nf[:, :n_noise]]), np.column_stack([zv.numpy(), nv[:, :n_noise]])
        lgn, lgns = fit_logistic(a, yf, device)
        res["noise"].append({"noise": n_noise, "knn_best": sweep(a, yf, b, yv, device, ks=K_GRID[:-1])["best"],
                             "logistic_val": accuracy(logistic_proba(lgn, lgns.transform(b)) > 0.5, yv)})
    res["contrast"] = []                                                      # nearest / farthest distance, Gaussian data
    for dim in CONTRAST_DIMS:
        pts, qs = torch.tensor(rng.normal(size=(len(xf), dim))), torch.tensor(rng.normal(size=(200, dim)))
        dd = torch.cdist(qs, pts)
        res["contrast"].append({"dim": dim, "near_over_far": float((dd.min(1).values / dd.max(1).values).mean()),
                                "cube_edge_10_of_1000": float(0.01 ** (1 / dim))})

    # 7. The bill arrives at prediction time.
    res["cost"] = {"stored_numbers": int(xf.size), "logistic_numbers": xf.shape[1] + 1, "distances_per_query": len(xf),
                   "distances_val": len(xf) * len(xv)}

    # 8. The test set, once. Validation chose the features (location only) and k; refit = store all training districts.
    k_map = res["map"]["best"]["k"]
    scf, sc_loc = Standardizer().fit(xtr), Standardizer().fit(xtr[:, LAT_LON])
    final = KNNClassifier(k_map).fit(sc_loc.transform(xtr[:, LAT_LON]), ytr, device)
    p_loc = final.predict_proba(sc_loc.transform(xt[:, LAT_LON]))
    p_all = KNNClassifier(k_best).fit(scf.transform(xtr), ytr, device).predict_proba(scf.transform(xt))
    lgf, lgfs = fit_logistic(xtr, ytr, device)
    plg = logistic_proba(lgf, lgfs.transform(xt))
    res["test"] = {"location_k": k_map, "location_acc": accuracy(p_loc > 0.5, yt), "location_log_loss": log_loss(p_loc, yt),
                   "all_four_k": k_best, "all_four_acc": accuracy(p_all > 0.5, yt), "all_four_log_loss": log_loss(p_all, yt),
                   "logistic_acc": accuracy(plg > 0.5, yt), "logistic_log_loss": log_loss(plg, yt),
                   "baseline_acc": float(1 - yt.mean()), "tree_acc": TREE_LESSON["test_acc"], "tree_log_loss": TREE_LESSON["test_log_loss"]}

    # 9. An honest check. Validation districts are surrounded by fitting districts. What if a whole region is new?
    #    Hide every fitting district within r km of each validation district, for a seeded sample of 1,000.
    rng = np.random.default_rng(SEED)
    some = rng.choice(len(xv), 1000, replace=False)
    la_f, lo_f = np.radians(ll_f.T)
    la_v, lo_v = np.radians(ll_v[some].T)
    cos = np.sin(la_v)[:, None] * np.sin(la_f) + np.cos(la_v)[:, None] * np.cos(la_f) * np.cos(lo_v[:, None] - lo_f)
    kms = 6371 * np.arccos(np.clip(cos, -1, 1))
    dd = torch.cdist(sc_ll.transform(ll_v[some]), sc_ll.transform(ll_f)).numpy()
    res["hidden_region"] = []
    for r in (0, 5, 10, 20, 50):
        near = np.argsort(np.where(kms >= r, dd + 1e-12 * np.arange(len(ll_f)), np.inf), axis=1)[:, :k_map]
        res["hidden_region"].append({"km": r, "acc": accuracy(yf[near].mean(1) > 0.5, yv[some])})

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"x": final.x.cpu(), "y": final.y.cpu(), "k": k_map, "mean": torch.tensor(sc_loc.mean),
                "std": torch.tensor(sc_loc.std), "features": ("latitude", "longitude")}, MODELS_DIR / "knn.pt")   # the "model" IS the data

    # Scatter samples for plots (the same seeded 1,200 districts as the previous lessons).
    pick = np.random.default_rng(1).choice(len(xf), 1200, replace=False)
    hist.update(scatter_x=xf[pick], scatter_label=yf[pick], all_lat=xf[:, 2], all_lon=xf[:, 3], all_label=yf)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **hist)
    print(f"k = {k_best}: validation {res['best']['val_acc']:.4f} (four features); location only, k = {k_map}: "
          f"validation {res['map']['best']['val_acc']:.4f}, test {res['test']['location_acc']:.4f}")
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
