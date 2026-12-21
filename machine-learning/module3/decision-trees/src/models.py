"""A decision tree (CART) written with PyTorch tensors, plus the logistic regression of the previous lesson.

A tree asks one yes/no question at a time:  "is feature j ≤ threshold?"
    root       the first question, asked to every district
    node       a question; left branch = "yes, ≤ threshold", right branch = "no, > threshold"
    leaf       no more questions: predict the majority class of the training districts that landed there
               (and their share of "yes" as a probability)

Learning = choosing the questions. CART grows the tree greedily, top-down:
    at each node, try every feature and every threshold (midpoints between sorted values),
    keep the split whose two children are the least mixed, measured by the weighted impurity
        G = n_left/n · H(left) + n_right/n · H(right)
        Gini:     H = 1 − Σ_k p_k²             entropy:  H = −Σ_k p_k log2 p_k
    then do the same inside each child, until a node is pure or a limit stops it
    (max_depth, min_samples_leaf).
There is no loss.backward() here: a split is chosen by search, not by gradient descent.
The search itself is vectorised: sort each feature once, then a cumulative sum of one-hot labels
gives the class counts of the left child for every threshold at once.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


# ---------- impurity ----------

def gini(counts: torch.Tensor) -> torch.Tensor:
    """Gini impurity 1 − Σ p_k² of class counts (..., K): the chance that a district picked at random is
    mislabelled when it gets a label drawn at random from the node's own class shares. 0 = pure."""
    n = counts.sum(-1, keepdim=True)
    p = counts / n.clamp_min(1)
    return 1.0 - (p * p).sum(-1)


def entropy(counts: torch.Tensor) -> torch.Tensor:
    """Entropy −Σ p_k log2 p_k in bits. 0 = pure, 1 = a 50/50 node (two classes)."""
    n = counts.sum(-1, keepdim=True)
    p = counts / n.clamp_min(1)
    return -(torch.where(p > 0, p * torch.log2(p), torch.zeros_like(p))).sum(-1)


def misclassification(counts: torch.Tensor) -> torch.Tensor:
    """Share of the node that is NOT the majority class. Shown in the lesson to explain why it is not used."""
    n = counts.sum(-1)
    return 1.0 - counts.max(-1).values / n.clamp_min(1)


CRITERIA = {"gini": gini, "entropy": entropy, "misclassification": misclassification}


@dataclass
class Split:
    feature: int
    threshold: float
    impurity: float        # weighted impurity of the two children, G
    gain: float            # impurity of the parent − G
    n_left: int
    n_right: int


def split_scores(x: torch.Tensor, y1h: torch.Tensor, criterion: str = "gini", min_leaf: int = 1):
    """Weighted child impurity G for every (threshold, feature) at once.

    x: (n, d) features, y1h: (n, K) one-hot labels.
    Returns (G, thresholds, n_left), each (n − 1, d); G is +inf where a split is not allowed
    (two equal values, or a child smaller than min_leaf).
    """
    n = x.shape[0]
    xs, order = torch.sort(x, dim=0, stable=True)                     # each column sorted
    ys = y1h[order]                                                    # (n, d, K): labels in that order
    left = torch.cumsum(ys, dim=0)[:-1]                                # class counts left of each cut
    right = y1h.sum(0) - left
    n_left = torch.arange(1, n, dtype=x.dtype, device=x.device)[:, None].expand(-1, x.shape[1])
    h = CRITERIA[criterion]
    g = (n_left * h(left) + (n - n_left) * h(right)) / n
    ok = (xs[:-1] < xs[1:]) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
    g = torch.where(ok, g, torch.full_like(g, float("inf")))
    thr = xs[:-1] / 2 + xs[1:] / 2                                     # midpoint between neighbours
    thr = torch.where(thr == xs[1:], xs[:-1], thr)                    # (rounding guard, as scikit-learn)
    return g, thr, n_left


def best_split(x: torch.Tensor, y1h: torch.Tensor, criterion: str = "gini", min_leaf: int = 1) -> Split | None:
    """The question that leaves the two children least mixed, or None if no split is allowed."""
    if x.shape[0] < 2:
        return None
    g, thr, n_left = split_scores(x, y1h, criterion, min_leaf)
    best_per_feature, pos = g.min(dim=0)                               # first (smallest) threshold wins ties
    j = int(torch.argmin(best_per_feature))                            # first feature wins ties
    if not torch.isfinite(best_per_feature[j]):
        return None
    i = int(pos[j])
    parent = float(CRITERIA[criterion](y1h.sum(0)))
    return Split(j, float(thr[i, j]), float(g[i, j]), parent - float(g[i, j]), int(n_left[i, j]),
                 x.shape[0] - int(n_left[i, j]))


# ---------- the tree ----------

@dataclass
class DecisionTree:
    """CART classifier. Nodes are stored in flat lists, like scikit-learn's tree_ object (node 0 = root)."""
    max_depth: int | None = None
    min_samples_leaf: int = 1
    criterion: str = "gini"
    feature: list = field(default_factory=list)      # −1 for a leaf
    threshold: list = field(default_factory=list)
    left: list = field(default_factory=list)
    right: list = field(default_factory=list)
    counts: list = field(default_factory=list)       # training class counts in the node
    depth: list = field(default_factory=list)

    def fit(self, x, y, n_classes: int = 2, device: torch.device | None = None) -> "DecisionTree":
        x = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device).to(torch.float64)
        y = torch.as_tensor(np.asarray(y), device=device).long()
        y1h = nn.functional.one_hot(y, n_classes).to(torch.float64)
        self.n_classes = n_classes
        for name in ("feature", "threshold", "left", "right", "counts", "depth"):
            getattr(self, name).clear()
        stack = [(torch.arange(len(y), device=x.device), 0, None, False)]    # depth-first, left child first
        while stack:
            idx, d, parent, is_left = stack.pop()
            node = self._add(y1h[idx].sum(0), d)
            if parent is not None:
                (self.left if is_left else self.right)[parent] = node
            pure = int((y1h[idx].sum(0) > 0).sum()) <= 1
            limit = self.max_depth is not None and d >= self.max_depth
            if pure or limit or len(idx) < 2 * self.min_samples_leaf:
                continue
            s = best_split(x[idx], y1h[idx], self.criterion, self.min_samples_leaf)
            if s is None:
                continue
            self.feature[node], self.threshold[node] = s.feature, s.threshold
            go_left = x[idx, s.feature] <= s.threshold
            stack.append((idx[~go_left], d + 1, node, False))
            stack.append((idx[go_left], d + 1, node, True))
        return self

    def _add(self, counts, d) -> int:
        self.feature.append(-1), self.threshold.append(0.0), self.left.append(-1), self.right.append(-1)
        self.counts.append(counts.cpu().numpy()), self.depth.append(d)
        return len(self.feature) - 1

    # --- reading the tree ---
    @property
    def n_nodes(self) -> int:
        return len(self.feature)

    def is_leaf(self, node: int, max_depth: int | None = None) -> bool:
        return self.feature[node] < 0 or (max_depth is not None and self.depth[node] >= max_depth)

    def n_leaves(self, max_depth: int | None = None) -> int:
        return sum(self.is_leaf(i, max_depth) for i in self._reachable(max_depth))

    def get_depth(self) -> int:
        return max(self.depth[i] for i in range(self.n_nodes) if self.feature[i] < 0)

    def _reachable(self, max_depth=None):
        out, stack = [], [0]
        while stack:
            i = stack.pop()
            out.append(i)
            if not self.is_leaf(i, max_depth):
                stack += [self.right[i], self.left[i]]
        return out

    def apply(self, x, max_depth: int | None = None) -> np.ndarray:
        """The leaf each row lands in. max_depth cuts the grown tree: because growth is greedy and top-down,
        the first d levels of a full tree ARE the tree you get with max_depth = d."""
        x = np.asarray(x, dtype=np.float32).astype(np.float64)
        feat, thr = np.array(self.feature), np.array(self.threshold)
        lft, rgt, dep = np.array(self.left), np.array(self.right), np.array(self.depth)
        node = np.zeros(len(x), dtype=np.int64)
        while True:
            active = feat[node] >= 0
            if max_depth is not None:
                active &= dep[node] < max_depth
            if not active.any():
                return node
            a = np.flatnonzero(active)
            go_left = x[a, feat[node[a]]] <= thr[node[a]]
            node[a] = np.where(go_left, lft[node[a]], rgt[node[a]])

    def predict_proba(self, x, max_depth: int | None = None) -> np.ndarray:
        """Class shares of the training districts in the leaf: probabilities that move in steps."""
        c = np.array(self.counts)[self.apply(x, max_depth)]
        return c / c.sum(1, keepdims=True)

    def predict(self, x, max_depth: int | None = None) -> np.ndarray:
        return self.predict_proba(x, max_depth).argmax(1)    # majority vote (ties: the lower class, as scikit-learn)

    def rules(self, names, max_depth: int | None = None, digits: int = 2) -> list[dict]:
        """One rule per leaf: the AND of the answers on the path from the root, and what the leaf says."""
        out = []

        def walk(i, conds):
            if self.is_leaf(i, max_depth):
                c = self.counts[i]
                out.append({"if": conds, "n": int(c.sum()), "counts": [int(v) for v in c],
                            "predict": int(np.argmax(c)), "p_yes": float(c[-1] / c.sum()), "node": i})
                return
            f, t = names[self.feature[i]], round(self.threshold[i], digits)
            walk(self.left[i], conds + [f"{f} <= {t:g}"])
            walk(self.right[i], conds + [f"{f} > {t:g}"])

        walk(0, [])
        return out


# ---------- the previous lesson's model, for comparison ----------

class Standardizer:
    """z = (x − mean) / std, statistics learned from the fitting set only (logistic regression needs it; a tree does not)."""

    def fit(self, x):
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        return self

    def transform(self, x):
        return torch.tensor((x - self.mean) / self.std, dtype=torch.float64)


def train_logistic(z, y, device, steps: int = 2000, lr: float = 0.5):
    """Logistic regression from the previous lesson: nn.Linear + BCEWithLogitsLoss, full-batch gradient descent."""
    model = nn.Linear(z.shape[1], 1, dtype=torch.float64).to(device)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    z, t = z.to(device), torch.as_tensor(y).reshape(-1, 1).to(device=device, dtype=torch.float64)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(model(z), t).backward()
        opt.step()
    return model.cpu()


@torch.no_grad()
def logistic_proba(model, z) -> np.ndarray:
    return torch.sigmoid(model(z)).numpy().squeeze(-1)


# ---------- metrics ----------

def accuracy(pred, label) -> float:
    return float((np.asarray(pred) == np.asarray(label)).mean())


def log_loss(p, label, eps: float = 1e-15) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-(label * np.log(p) + (1 - label) * np.log(1 - p)).mean())
