"""k-Nearest Neighbors written with PyTorch tensors, plus the logistic regression of an earlier lesson.

There is nothing to train. fit() only stores the districts; all the work happens at prediction time:
    1. measure the distance from the new district to EVERY stored district      torch.cdist
    2. keep the k smallest distances                                             torch.topk
    3. let those k neighbors vote: the majority class is the prediction,
       the share of "yes" votes is the probability

"Near" depends on the units of the features, so standardize first (Standardizer).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


# ---------- scaling ----------

class Standardizer:
    """z = (x − mean) / std, statistics learned from the fitting set only."""

    def fit(self, x):
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        return self

    def transform(self, x):
        return torch.tensor((x - self.mean) / self.std, dtype=torch.float64)


# ---------- k-NN ----------

class KNNClassifier:
    """Majority vote of the k nearest stored examples. p = 2: Euclidean distance, p = 1: Manhattan."""

    def __init__(self, k: int = 5, p: float = 2.0, weights: str = "uniform"):
        self.k, self.p, self.weights = k, p, weights

    def fit(self, x, y, device=None):
        self.x = torch.as_tensor(x, dtype=torch.float64, device=device)      # "training" = remembering
        self.y = torch.as_tensor(y, device=device).long()
        return self

    def neighbors(self, q, k: int | None = None, chunk: int = 1000):
        """Distances and indices of the k nearest stored examples, nearest first: two (n_queries, k) tensors."""
        q = torch.as_tensor(q, dtype=torch.float64, device=self.x.device)
        first = 1e-12 * torch.arange(len(self.x), device=self.x.device)      # equal distances: the one stored first wins
        near, dists = [], []
        for part in q.split(chunk):                                          # chunks keep the memory small
            dist = torch.cdist(part, self.x, p=self.p, compute_mode="donot_use_mm_for_euclid_dist")
            _, idx = torch.topk(dist + first, k or self.k, largest=False)
            near.append(idx), dists.append(dist.gather(1, idx))
        return torch.cat(dists), torch.cat(near)

    def predict_proba(self, q) -> np.ndarray:
        """Share of the votes that say "yes" (class 1)."""
        dist, idx = self.neighbors(q)
        votes = self.y[idx].double()
        if self.weights == "uniform":
            return votes.mean(dim=1).cpu().numpy()
        w = 1.0 / dist                                                       # nearer neighbors count more
        exact = torch.isinf(w)                                               # distance 0: only the exact matches vote
        w = torch.where(exact.any(dim=1, keepdim=True), exact.double(), w)
        return ((w * votes).sum(dim=1) / w.sum(dim=1)).cpu().numpy()

    def predict(self, q) -> np.ndarray:
        return (self.predict_proba(q) > 0.5).astype(np.int64)


def vote_shares(neighbor_labels: torch.Tensor, ks) -> dict[int, np.ndarray]:
    """P(yes) for many k from ONE sorted neighbor list: the first k columns are the k nearest."""
    running = neighbor_labels.double().cumsum(dim=1)
    return {k: (running[:, k - 1] / k).cpu().numpy() for k in ks}


# ---------- the earlier lesson's model, for comparison ----------

def train_logistic(z, y, device, steps: int = 2000, lr: float = 0.5):
    """Logistic regression: nn.Linear + BCEWithLogitsLoss, full-batch gradient descent."""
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
