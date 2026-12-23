"""Support Vector Machines written with PyTorch tensors.

Two ways to train the same idea, "separate the classes with the widest possible street":

  LinearSVM   the primal problem  ½‖w‖² + C · Σ max(0, 1 − y·score), by gradient descent.
              It is logistic regression with another loss (hinge) and a penalty on w.
  KernelSVM   the dual problem, by Sequential Minimal Optimization (SMO; pairs chosen as in LIBSVM).
              It only ever needs the similarity K(a, b) between two districts, so the boundary can bend.

Labels are 0 / 1 outside and −1 / +1 inside, as in every SVM textbook. Standardize the features first.
"""
from __future__ import annotations

from collections import OrderedDict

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


def signs(y) -> torch.Tensor:
    """0 / 1 labels → −1 / +1."""
    return 2.0 * torch.as_tensor(np.asarray(y), dtype=torch.float64) - 1.0


# ---------- the primal: hinge loss ----------

def hinge_loss(score: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """0 once a district is on the right side AND outside the street (t · score ≥ 1), then grows linearly."""
    return torch.clamp(1 - t * score, min=0)


def train_linear_svm(z, y, C: float = 1.0, steps: int = 3000, lr: float = 0.05):
    """nn.Linear + hinge loss + ½‖w‖². The objective is divided by C·n, which does not move its minimum."""
    model = nn.Linear(z.shape[1], 1, dtype=torch.float64)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    decay = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.001, total_iters=steps)
    t = signs(y)
    for _ in range(steps):
        opt.zero_grad()
        score = model(z).squeeze(-1)
        loss = hinge_loss(score, t).mean() + 0.5 * model.weight.square().sum() / (C * len(z))
        loss.backward()
        opt.step(), decay.step()
    return model


# ---------- the dual: kernels ----------

def linear_kernel(a, b):
    return a @ b.T


def rbf_kernel(a, b, gamma: float):
    """exp(−gamma · distance²): 1 for the same place, fading to 0 far away."""
    dist = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
    return torch.exp(-gamma * dist ** 2)


class KernelSVM:
    """kernel="linear" or "rbf". After fit(): alpha (one weight per district, most of them 0) and b."""

    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma: float = 1.0, tol: float = 1e-3, cache_rows: int = 2000):
        self.C, self.kernel, self.gamma, self.tol, self.cache_rows = C, kernel, gamma, tol, cache_rows

    def K(self, a, b):
        return linear_kernel(a, b) if self.kernel == "linear" else rbf_kernel(a, b, self.gamma)

    @torch.no_grad()
    def fit(self, z, y, max_iter: int = 2_000_000):
        """SMO: pick the two districts that break the rules the most, solve for those two exactly, repeat.

        s_i = t_i − Σ_j alpha_j t_j K(i, j) is the b that district i asks for. At the solution every district agrees:
        max of s over "alpha·t may go up" ≤ min of s over "alpha·t may go down" (within tol)."""
        z = torch.as_tensor(z, dtype=torch.float64)
        t, n, C, inf = signs(y), len(z), self.C, float("inf")
        diag = (z * z).sum(1) if self.kernel == "linear" else torch.ones(n, dtype=torch.float64)
        sign, alpha, kdiag = t.tolist(), [0.0] * n, diag.tolist()
        up = torch.where(t > 0, t, -inf)                              # s where alpha·t may go up, −inf elsewhere
        down = torch.where(t < 0, t, inf)                             # s where alpha·t may go down, +inf elsewhere
        cache: OrderedDict[int, torch.Tensor] = OrderedDict()

        def row(i):
            if i in cache:
                cache.move_to_end(i)
            else:
                cache[i] = self.K(z[i:i + 1], z)[0]
                if len(cache) > self.cache_rows:
                    cache.popitem(last=False)
            return cache[i]

        for it in range(max_iter):
            i = int(up.argmax())
            high, low = float(up[i]), float(down.min())
            if high - low <= self.tol:
                break
            Ki = row(i)
            curve = (diag - 2 * Ki).add_(kdiag[i]).clamp_(min=1e-12)       # ‖φ(i) − φ(j)‖²
            gap = (high - down).clamp_(min=0)
            j = int(gap.square_().div_(curve).argmax())                    # the partner that improves the objective most
            step = (high - float(down[j])) / float(curve[j])
            step = min(step, C - alpha[i] if sign[i] > 0 else alpha[i], alpha[j] if sign[j] > 0 else C - alpha[j])
            si, sj = high, float(down[j])
            change = (Ki - row(j)).mul_(step)
            up.sub_(change), down.sub_(change)
            for k, s, move in ((i, si, step), (j, sj, -step)):             # alpha·t of i goes up, of j goes down
                a = alpha[k] + sign[k] * move
                a = 0.0 if a < 1e-10 * C else C if a > C * (1 - 1e-10) else a
                alpha[k], s = a, s - float(change[k])
                may_up, may_down = (a < C, a > 0) if sign[k] > 0 else (a > 0, a < C)
                up[k], down[k] = s if may_up else -inf, s if may_down else inf
        self.n_iter, self.b = it, (high + low) / 2
        self.alpha = torch.tensor(alpha, dtype=torch.float64)
        self.support = torch.nonzero(self.alpha > 0).squeeze(1)            # the support vectors
        self.sv, self.coef = z[self.support], (self.alpha * t)[self.support]
        return self

    @torch.no_grad()
    def score(self, z, chunk: int = 1000):
        """Σ over support vectors of alpha·t·K(sv, z), plus b. Every other district is gone."""
        z = torch.as_tensor(z, dtype=torch.float64)
        return torch.cat([self.K(part, self.sv) @ self.coef + self.b for part in z.split(chunk)])

    def predict(self, z) -> np.ndarray:
        return (self.score(z) > 0).long().numpy()

    @property
    def w(self) -> torch.Tensor:
        """Linear kernel only: the weights, rebuilt from the support vectors."""
        return self.coef @ self.sv

    @property
    def street_width(self) -> float:
        return 2 / float(self.w.norm())


# ---------- other lines, for comparison ----------

def perceptron_line(z, y, rng, lr: float = 0.1, max_steps: int = 5000):
    """Any line that separates the classes: start at random, fix one mistake at a time, stop at zero mistakes."""
    z, t = np.asarray(z), 2.0 * np.asarray(y) - 1
    w, b = rng.normal(size=z.shape[1]) * 2, rng.normal() * 2
    for _ in range(max_steps):
        wrong = np.flatnonzero(t * (z @ w + b) <= 0)
        if len(wrong) == 0:
            return w, b
        j = rng.choice(wrong)
        w, b = w + lr * t[j] * z[j], b + lr * t[j]
    return None


def train_logistic(z, y, steps: int = 2000, lr: float = 0.5):
    """Logistic regression of an earlier lesson: nn.Linear + BCEWithLogitsLoss, full-batch gradient descent."""
    model = nn.Linear(z.shape[1], 1, dtype=torch.float64)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    target = torch.as_tensor(y).reshape(-1, 1).double()
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(model(z), target).backward()
        opt.step()
    return model


@torch.no_grad()
def linear_predict(model, z) -> np.ndarray:
    return (model(z).squeeze(-1) > 0).long().numpy()


def accuracy(pred, label) -> float:
    return float((np.asarray(pred) == np.asarray(label)).mean())
