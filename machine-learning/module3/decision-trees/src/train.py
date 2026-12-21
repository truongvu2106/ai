"""Every experiment of the lesson in one run.

    python -m src.train

Same districts and the same question as the previous lessons: is the median house value above $200,000?
New model: a decision tree, grown by our own CART code (src/models.py) and checked against scikit-learn.
  1. the first question: every feature, every threshold, scored by Gini impurity
  2. why not score a split by accuracy? a real split that accuracy cannot see
  3. grow greedily: the rules of a small tree; Gini vs entropy vs misclassification
  4. boxes, not lines: latitude/longitude and income/house age, tree vs logistic regression
  5. grow until pure: the depth sweep, overfitting
  6. control the tree: max_depth, min_samples_leaf, cost-complexity pruning (scikit-learn)
  7. what a tree's probabilities look like, and how much the tree moves when the data moves a little
  8. the test set, once

Writes outputs/results.json, outputs/history.npz and outputs/models/*.pt.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from .config import (CRITERION, DEPTHS, FEATURE_NAMES, FEATURES, GD_LR, GD_STEPS, GRID, HISTORY_PATH, INCOME_AGE, LAT_LON,
                     MIN_LEAF_GRID, MODELS_DIR, OUTPUT_DIR, RESULTS_PATH, SEED, SHAKE_RUNS, SHAKE_SHARE, THRESHOLD, get_device,
                     set_seed)
from .data import binary_label, load_split
from .models import (CRITERIA, DecisionTree, Standardizer, accuracy, best_split, logistic_proba, log_loss, split_scores,
                     train_logistic)


def counts(y) -> list[int]:
    return [int((y == 0).sum()), int((y == 1).sum())]


def node_report(y_left, y_right) -> dict:
    """Impurity of a parent and of its two children, with Gini, entropy and misclassification."""
    out = {"left": counts(y_left), "right": counts(y_right)}
    for name, h in CRITERIA.items():
        c = lambda v: h(torch.tensor(counts(v), dtype=torch.float64)).item()
        n_l, n_r = len(y_left), len(y_right)
        parent = c(np.concatenate([y_left, y_right]))
        children = (n_l * c(y_left) + n_r * c(y_right)) / (n_l + n_r)
        out[name] = {"parent": parent, "left": c(y_left), "right": c(y_right), "children": children,
                     "gain": parent - children}
    return out


def fit_logistic(x_fit, y_fit, device):
    sc = Standardizer().fit(x_fit)
    return train_logistic(sc.transform(x_fit), y_fit, device, GD_STEPS, GD_LR), sc


def region_grid(predict, lo, hi, n=GRID) -> np.ndarray:
    """Predicted class on an n × n grid (rows: second feature from high to low, so row 0 is the top)."""
    a = np.linspace(lo[0], hi[0], n)
    b = np.linspace(hi[1], lo[1], n)
    aa, bb = np.meshgrid(a, b)
    return predict(np.column_stack([aa.ravel(), bb.ravel()])).reshape(n, n).astype(np.uint8)


def tree_nodes(tree: DecisionTree, max_depth: int) -> list[dict]:
    """The top of a tree as a list of nodes (for drawing): id, depth, question, children, counts."""
    out = []
    for i in range(tree.n_nodes):
        if tree.depth[i] > max_depth:
            continue
        leaf = tree.is_leaf(i, max_depth)
        c = tree.counts[i]
        out.append({"id": i, "depth": tree.depth[i], "feature": None if leaf else FEATURES[tree.feature[i]],
                    "threshold": None if leaf else tree.threshold[i], "left": None if leaf else tree.left[i],
                    "right": None if leaf else tree.right[i], "counts": [int(v) for v in c],
                    "p_yes": float(c[1] / c.sum())})
    return out


def sklearn_check(x_fit, y_fit, x_val, y_val, ours: DecisionTree) -> dict | None:
    """The same tree from scikit-learn (an optimised CART): do we grow the same questions?"""
    try:
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return None
    out = {"depth": {}}
    for d in (1, 2, 3, 4, 6, 8, 10):
        sk = DecisionTreeClassifier(max_depth=d, random_state=0).fit(x_fit, y_fit)
        out["depth"][str(d)] = {"agree_val": accuracy(sk.predict(x_val), ours.predict(x_val, d)),
                                "leaves_sk": int(sk.get_n_leaves()), "leaves_ours": ours.n_leaves(d)}
    sk = DecisionTreeClassifier(random_state=0).fit(x_fit, y_fit)
    out["full"] = {"agree_val": accuracy(sk.predict(x_val), ours.predict(x_val)), "leaves_sk": int(sk.get_n_leaves()),
                   "leaves_ours": ours.n_leaves(), "val_acc_sk": float(sk.score(x_val, y_val))}
    out["root_same"] = bool(sk.tree_.feature[0] == ours.feature[0] and abs(sk.tree_.threshold[0] - ours.threshold[0]) < 1e-6)
    return out



def pruning(x_fit, y_fit, x_val, y_val) -> dict | None:
    """Minimal cost-complexity pruning, R_alpha(T) = R(T) + alpha·|leaves|, with scikit-learn's ccp_alpha."""
    try:
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return None
    path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(x_fit, y_fit)
    alphas = np.unique(np.quantile(path.ccp_alphas[:-1], np.linspace(0, 1, 60)))
    rows = []
    for a in alphas:
        m = DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(x_fit, y_fit)
        rows.append({"alpha": float(a), "leaves": int(m.get_n_leaves()), "val_acc": float(m.score(x_val, y_val)),
                     "train_acc": float(m.score(x_fit, y_fit))})
    best = max(rows, key=lambda r: (round(r["val_acc"], 4), r["alpha"]))     # ties: the smaller tree
    return {"rows": rows, "best": best}


def main() -> None:
    set_seed()
    torch.set_num_threads(1)
    device = get_device(verbose=True)
    d = load_split()
    (x_fit, p_fit), (x_val, p_val), (x_test, p_test), (x_train, p_train) = d["fit"], d["val"], d["test"], d["train"]
    print(f"fit {len(x_fit)} districts, validation {len(x_val)}, test {len(x_test)}")
    xf, xv, xt, xtr = (x[list(FEATURES)].to_numpy() for x in (x_fit, x_val, x_test, x_train))
    yf, yv, yt, ytr = (binary_label(p, THRESHOLD) for p in (p_fit, p_val, p_test, p_train))
    res: dict = {"threshold": THRESHOLD, "features": list(FEATURES), "feature_names": list(FEATURE_NAMES),
                 "data": {"n_fit": len(xf), "n_val": len(xv), "n_test": len(xt), "pos_fit": int(yf.sum()),
                          "pos_share_fit": float(yf.mean()), "pos_share_val": float(yv.mean())},
                 "baseline": {"val_acc": float(1 - yv.mean())}}
    hist: dict[str, np.ndarray] = {}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. The first question. Score every threshold of every feature by the weighted Gini of the children.
    xt64 = torch.tensor(xf.astype(np.float32), dtype=torch.float64, device=device)
    y1h = nn.functional.one_hot(torch.tensor(yf, device=device), 2).to(torch.float64)
    root = best_split(xt64, y1h, CRITERION)
    g, thr, _ = split_scores(xt64, y1h, CRITERION)
    gm, _, _ = split_scores(xt64, y1h, "misclassification")
    per_feature = []
    for j, name in enumerate(FEATURES):
        i = int(torch.argmin(g[:, j]))
        per_feature.append({"feature": name, "threshold": float(thr[i, j]), "children_gini": float(g[i, j])})
    go_left = xf[:, root.feature] <= root.threshold
    res["root"] = {"feature": FEATURES[root.feature], "threshold": root.threshold, "gini_parent": root.gain + root.impurity,
                   "gini_children": root.impurity, "gain": root.gain, "per_feature": per_feature,
                   "n_candidates": int(torch.isfinite(g).sum()),
                   "left": {"n": int(go_left.sum()), "p_yes": float(yf[go_left].mean())},
                   "right": {"n": int((~go_left).sum()), "p_yes": float(yf[~go_left].mean())},
                   "acc_fit": accuracy(np.where(go_left, 0, 1), yf), "acc_val":
                       accuracy(np.where(xv[:, root.feature] <= root.threshold, 0, 1), yv)}
    ok = torch.isfinite(g[:, 0])
    keep = torch.nonzero(ok).squeeze(1).cpu().numpy()
    keep = keep[np.linspace(0, len(keep) - 1, 400).astype(int)]           # 400 thresholds are plenty for a curve
    hist.update(root_thr=thr[keep, 0].cpu().numpy(), root_gini=g[keep, 0].cpu().numpy(),
                root_miscl=gm[keep, 0].cpu().numpy())

    # 2. Accuracy cannot see a useful split: inside "income <= root", split at the best Gini threshold.
    xl, yl = xf[go_left], yf[go_left]
    s2 = best_split(torch.tensor(xl.astype(np.float32), dtype=torch.float64),
                    nn.functional.one_hot(torch.tensor(yl), 2).to(torch.float64), CRITERION)
    m2 = xl[:, s2.feature] <= s2.threshold
    res["blind_split"] = {"feature": FEATURES[s2.feature], "threshold": s2.threshold, **node_report(yl[m2], yl[~m2])}

    # 3. Grow the full tree once (greedy, top-down). Cutting it at depth d gives the max_depth = d tree.
    t0 = time.time()
    full = DecisionTree(criterion=CRITERION).fit(xf, yf, device=device)
    res["full"] = {"seconds": time.time() - t0, "nodes": full.n_nodes, "leaves": full.n_leaves(), "depth": full.get_depth(),
                   "train_acc": accuracy(full.predict(xf), yf), "val_acc": accuracy(full.predict(xv), yv)}
    sizes = np.array([full.counts[i].sum() for i in range(full.n_nodes) if full.feature[i] < 0])
    res["full"].update(leaves_one=int((sizes == 1).sum()), leaf_median=float(np.median(sizes)))
    res["rules_depth2"] = full.rules(FEATURES, max_depth=2)
    res["tree_top"] = tree_nodes(full, 3)
    res["sklearn"] = sklearn_check(xf, yf, xv, yv, full)
    res["criteria"] = {}
    for crit in ("gini", "entropy", "misclassification"):
        t = full if crit == CRITERION else DecisionTree(criterion=crit).fit(xf, yf, device=device)
        res["criteria"][crit] = {str(dd): accuracy(t.predict(xv, dd), yv) for dd in (2, 4, 6, 8, 10)}

    # 4. Boxes, not lines. Location only (latitude, longitude), and income + house age.
    lo_ll, hi_ll = xf[:, LAT_LON].min(0), xf[:, LAT_LON].max(0)
    # grid in (longitude, latitude) order for a map: x = longitude, y = latitude
    ll_fit, ll_val = xf[:, LAT_LON], xv[:, LAT_LON]
    tree_ll = DecisionTree(criterion=CRITERION).fit(ll_fit, yf, device=device)
    lg_ll, sc_ll = fit_logistic(ll_fit, yf, device)
    map_depths = (1, 2, 3, 4, 6, 8, 12)
    as_lonlat = lambda f: (lambda q: f(q[:, ::-1]))                         # grid gives (lon, lat); models want (lat, lon)
    lon_lo, lon_hi = (float(lo_ll[1]) - 0.2, float(hi_ll[1]) + 0.2)
    lat_lo, lat_hi = (float(lo_ll[0]) - 0.2, float(hi_ll[0]) + 0.2)
    for dd in map_depths:
        hist[f"map_tree_d{dd}"] = region_grid(as_lonlat(lambda q, dd=dd: tree_ll.predict(q, dd)), (lon_lo, lat_lo), (lon_hi, lat_hi))
    hist["map_tree_full"] = region_grid(as_lonlat(tree_ll.predict), (lon_lo, lat_lo), (lon_hi, lat_hi))
    hist["map_logistic"] = region_grid(as_lonlat(lambda q: (logistic_proba(lg_ll, sc_ll.transform(q)) > 0.5)),
                                       (lon_lo, lat_lo), (lon_hi, lat_hi))
    res["map"] = {"lon": [lon_lo, lon_hi], "lat": [lat_lo, lat_hi],
                  "logistic_val": accuracy(logistic_proba(lg_ll, sc_ll.transform(ll_val)) > 0.5, yv),
                  "tree_val": {str(dd): accuracy(tree_ll.predict(ll_val, dd), yv) for dd in map_depths},
                  "tree_leaves": {str(dd): tree_ll.n_leaves(dd) for dd in map_depths},
                  "full_val": accuracy(tree_ll.predict(ll_val), yv), "full_leaves": tree_ll.n_leaves(),
                  "rules_depth3": tree_ll.rules(("latitude", "longitude"), max_depth=3)}
    ia_fit, ia_val = xf[:, INCOME_AGE], xv[:, INCOME_AGE]
    tree_ia = DecisionTree(criterion=CRITERION).fit(ia_fit, yf, device=device)
    lg_ia, sc_ia = fit_logistic(ia_fit, yf, device)
    w = lg_ia.weight.detach().numpy()[0] / sc_ia.std
    b = float(lg_ia.bias.detach().numpy()[0] - (w * sc_ia.mean).sum())
    ia_box = ((0.0, 0.0), (15.0, 53.0))
    for dd in (1, 2, 3, 4, 6, 10):
        hist[f"ia_tree_d{dd}"] = region_grid(lambda q, dd=dd: tree_ia.predict(q, dd), *ia_box)
    res["income_age"] = {"logistic_w": [float(v) for v in w], "logistic_b": b,
                         "logistic_val": accuracy(logistic_proba(lg_ia, sc_ia.transform(ia_val)) > 0.5, yv),
                         "tree_val": {str(dd): accuracy(tree_ia.predict(ia_val, dd), yv) for dd in (1, 2, 3, 4, 6, 10)},
                         "tree_leaves": {str(dd): tree_ia.n_leaves(dd) for dd in (1, 2, 3, 4, 6, 10)},
                         "rules_depth3": tree_ia.rules(("income", "house_age"), max_depth=3)}
    # Trees do not care about the scale of a feature: only the ORDER of the values matters.
    mu, sd = xf.mean(0), xf.std(0)
    scaled = DecisionTree(criterion=CRITERION).fit((xf - mu) / sd, yf, device=device)
    res["scale"] = {"agree_val_depth8": accuracy(scaled.predict((xv - mu) / sd, 8), full.predict(xv, 8)),
                    "agree_val_full": accuracy(scaled.predict((xv - mu) / sd), full.predict(xv))}

    # 5. Grow until pure: training vs validation accuracy at every depth.
    res["depth_sweep"] = [{"depth": dd, "leaves": full.n_leaves(dd), "train_acc": accuracy(full.predict(xf, dd), yf),
                           "val_acc": accuracy(full.predict(xv, dd), yv)} for dd in DEPTHS]
    best_depth = max(res["depth_sweep"], key=lambda r: (round(r["val_acc"], 4), -r["depth"]))

    # 6. Control the tree: min_samples_leaf on validation, and cost-complexity pruning.
    leaf_rows = []
    for m in MIN_LEAF_GRID:
        t = full if m == 1 else DecisionTree(criterion=CRITERION, min_samples_leaf=m).fit(xf, yf, device=device)
        leaf_rows.append({"min_samples_leaf": m, "leaves": t.n_leaves(), "depth": t.get_depth(),
                          "train_acc": accuracy(t.predict(xf), yf), "val_acc": accuracy(t.predict(xv), yv)})
    best_leaf = max(leaf_rows, key=lambda r: (round(r["val_acc"], 4), r["min_samples_leaf"]))
    res["controls"] = {"best_depth": best_depth, "min_leaf": leaf_rows, "best_min_leaf": best_leaf,
                       "pruning": pruning(xf, yf, xv, yv)}
    tuned = DecisionTree(criterion=CRITERION, min_samples_leaf=best_leaf["min_samples_leaf"]).fit(xf, yf, device=device)

    # 7a. Probabilities from leaves: shares of "yes", in steps.
    lg4, sc4 = fit_logistic(xf, yf, device)
    p_full, p_tuned = full.predict_proba(xv)[:, 1], tuned.predict_proba(xv)[:, 1]
    p_lg = logistic_proba(lg4, sc4.transform(xv))
    sure = (p_full == 0) | (p_full == 1)
    res["proba"] = {"full_sure_share": float(sure.mean()), "full_sure_wrong": float(1 - accuracy(full.predict(xv)[sure], yv[sure])),
                    "full_log_loss": log_loss(p_full, yv), "tuned_log_loss": log_loss(p_tuned, yv),
                    "logistic_log_loss": log_loss(p_lg, yv), "logistic_val": accuracy(p_lg > 0.5, yv),
                    "tuned_distinct_p": int(len(np.unique(np.round(p_tuned, 6))))}

    # 7b. Shake the data: drop 5% of the fitting districts at random, grow again, compare.
    rng = np.random.default_rng(SEED)
    shakes = []
    for k in range(SHAKE_RUNS):
        keep = rng.random(len(xf)) > SHAKE_SHARE
        t = DecisionTree(criterion=CRITERION).fit(xf[keep], yf[keep], device=device)
        shakes.append({"root_feature": FEATURES[t.feature[0]], "root_threshold": t.threshold[0],
                       "val_acc": accuracy(t.predict(xv), yv), "disagree_full": 1 - accuracy(t.predict(xv), full.predict(xv)),
                       "disagree_depth3": 1 - accuracy(t.predict(xv, 3), full.predict(xv, 3)),
                       "same_top3": [t.feature[i] for i in range(3)] == [full.feature[i] for i in range(3)],
                       "tree_top": tree_nodes(t, 2)})
    res["shake"] = {"share": SHAKE_SHARE, "runs": shakes}

    # 8. The test set, once: the tuned tree refit on all training districts vs logistic regression vs always "no".
    final = DecisionTree(criterion=CRITERION, min_samples_leaf=best_leaf["min_samples_leaf"]).fit(xtr, ytr, device=device)
    lgf, scf = fit_logistic(xtr, ytr, device)
    res["test"] = {"tree_acc": accuracy(final.predict(xt), yt), "tree_leaves": final.n_leaves(),
                   "logistic_acc": accuracy(logistic_proba(lgf, scf.transform(xt)) > 0.5, yt),
                   "baseline_acc": float(1 - yt.mean()), "min_samples_leaf": best_leaf["min_samples_leaf"],
                   "tree_log_loss": log_loss(final.predict_proba(xt)[:, 1], yt),
                   "logistic_log_loss": log_loss(logistic_proba(lgf, scf.transform(xt)), yt)}
    torch.save({k: getattr(final, k) for k in ("feature", "threshold", "left", "right", "counts", "depth",
                                                "max_depth", "min_samples_leaf", "criterion")} | {"features": FEATURES},
               MODELS_DIR / "tree.pt")

    # 9. Scatter samples for the video (the same seeded 1,200 districts as the previous lessons).
    pick = np.random.default_rng(1).choice(len(xf), 1200, replace=False)
    hist.update(scatter_x=xf[pick], scatter_label=yf[pick], all_lat=xf[:, 2], all_lon=xf[:, 3], all_label=yf)

    OUTPUT_DIR.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, **hist)
    show = ("root", "full", "map", "controls", "proba", "test")
    print(json.dumps({k: res[k] for k in show if k != "controls"}, indent=1)[:4000])
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
