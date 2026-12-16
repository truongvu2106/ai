"""Logistic regression: the same linear score as before, turned into a probability.

    z = w·x + b              the score, now called the logit (log-odds)
    p = sigmoid(z)           P(y = 1 | x), always between 0 and 1
    loss = binary cross-entropy = the negative log-likelihood of the labels
    K classes: one logit per class, p = softmax(z), loss = cross-entropy

In PyTorch the model outputs logits; nn.BCEWithLogitsLoss / nn.CrossEntropyLoss apply the sigmoid / softmax
inside the loss (stable), and we call torch.sigmoid / torch.softmax only to read probabilities.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Standardizer:
    """z = (x − mean) / std, statistics learned from the fitting set only."""

    def fit(self, x):
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        return self

    def transform(self, x):
        return torch.tensor((x - self.mean) / self.std, dtype=torch.float64)


def train_logistic(z, y, device, steps, lr,
                   init=None, record=None, trace=None):
    """Binary logistic regression with the four-step loop. y: 0/1 labels (n,).

    init: optional (w, b) to start from (the default is all zeros).
    record: optional list; the loss of every step is appended to it.
    trace: optional list; the parameters (w..., b) before every step are appended to it.
    """
    model = nn.Linear(z.shape[1], 1, dtype=torch.float64).to(device)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    if init is not None:
        with torch.no_grad():
            model.weight.fill_(init[0]), model.bias.fill_(init[1])
    loss_fn = nn.BCEWithLogitsLoss()             # sigmoid + cross-entropy, stable
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    z, t = z.to(device), y.reshape(-1, 1).to(device=device, dtype=torch.float64)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(z), t)              # 1. logits  2. cross-entropy
        loss.backward()                          # 3. gradient: mean of (p − y)·x
        if trace is not None:
            trace.append(model.weight.detach().flatten().tolist() + model.bias.detach().tolist())
        opt.step()                               # 4. step
        if record is not None:
            record.append(loss.item())
    return model.cpu()


def train_sigmoid_mse(z, y, device, steps, lr, init=None, record=None, trace=None):
    """The tempting alternative: the same sigmoid output, but trained with MSE. Kept to show why we don't."""
    model = nn.Linear(z.shape[1], 1, dtype=torch.float64).to(device)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    if init is not None:
        with torch.no_grad():
            model.weight.fill_(init[0]), model.bias.fill_(init[1])
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    z, t = z.to(device), y.reshape(-1, 1).to(device=device, dtype=torch.float64)
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.mse_loss(torch.sigmoid(model(z)), t)
        loss.backward()
        if trace is not None:
            trace.append(model.weight.detach().flatten().tolist() + model.bias.detach().tolist())
        opt.step()
        if record is not None:
            record.append(loss.item())
    return model.cpu()


def train_mse_score(z, targets, device, steps, lr):
    """The Classification lesson's model: nn.Linear + MSE on 0/1 labels (n,) or one-hot targets (n, K)."""
    t = targets.reshape(len(targets), -1).to(device=device, dtype=torch.float64)
    model = nn.Linear(z.shape[1], t.shape[1], dtype=torch.float64).to(device)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    z = z.to(device)
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(model(z), t).backward()
        opt.step()
    return model.cpu()


def train_softmax(z, c, n_classes, device, steps, lr):
    """Multinomial (softmax) logistic regression: one logit per class, cross-entropy on the class index."""
    model = nn.Linear(z.shape[1], n_classes, dtype=torch.float64).to(device)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    loss_fn = nn.CrossEntropyLoss()              # softmax + cross-entropy
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    z, c = z.to(device), c.to(device)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(model(z), c).backward()
        opt.step()
    return model.cpu()


@torch.no_grad()
def logits(model, z):
    out = model(z).numpy()
    return out.squeeze(-1) if out.shape[1] == 1 else out


@torch.no_grad()
def predict_proba(model, z):
    """Read probabilities: sigmoid only here, never before BCEWithLogitsLoss."""
    return torch.sigmoid(model(z)).numpy().squeeze(-1)


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def softmax(v):
    e = np.exp(v - v.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict(p, cut=0.5):
    """The decision is separate from the model: "yes" when the probability is above the cut."""
    return (p > cut).astype(np.int64)


def accuracy(pred, label):
    return float((pred == label).mean())


def log_loss(p, label, eps=1e-15):
    """Mean binary cross-entropy (in nats): −[y log p + (1 − y) log(1 − p)]."""
    p = np.clip(p, eps, 1 - eps)
    return float(-(label * np.log(p) + (1 - label) * np.log(1 - p)).mean())


def confusion(pred, label):
    """Binary confusion counts."""
    return {"tp": int(((pred == 1) & (label == 1)).sum()), "fn": int(((pred == 0) & (label == 1)).sum()),
            "fp": int(((pred == 1) & (label == 0)).sum()), "tn": int(((pred == 0) & (label == 0)).sum())}


def calibration(p, label, bins=10):
    """Reliability diagram: in each probability bin, the mean predicted p vs the fraction that really is "yes"."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for k in range(bins):
        m = idx == k
        rows.append({"lo": float(edges[k]), "hi": float(edges[k + 1]), "n": int(m.sum()),
                     "mean_p": float(p[m].mean()) if m.any() else None,
                     "frac_yes": float(label[m].mean()) if m.any() else None})
    n = len(p)
    ece = sum(r["n"] / n * abs(r["mean_p"] - r["frac_yes"]) for r in rows if r["n"])
    return rows, float(ece)


def raw_line(model, scaler, row=0):
    """The logit in original units: z = w_raw · x + b_raw."""
    w = model.weight.detach().numpy()[row] / scaler.std
    b = float(model.bias.detach().numpy()[row] - (w * scaler.mean).sum())
    return w, b
