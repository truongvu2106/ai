"""A linear classifier built only from what the regression lessons taught:
a score s = w·x + b from nn.Linear, trained with MSE on 0/1 labels, then a decision rule.

    binary:     predict "yes" when s > 0.5
    K classes:  one score per class (one-hot targets), predict the class with the largest score

This is "regression on the labels". It works, and the lesson shows where it breaks.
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


def train_scores(z, targets, device, steps, lr):
    """The four-step loop of Linear Regression. targets: 0/1 labels (n,) or one-hot (n, K)."""
    t = targets.reshape(len(targets), -1).to(torch.float64)
    model = nn.Linear(z.shape[1], t.shape[1], dtype=torch.float64).to(device)
    nn.init.zeros_(model.weight), nn.init.zeros_(model.bias)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    z, t = z.to(device), t.to(device)
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(z), t)   # 1. score  2. measure the miss
        loss.backward()                              # 3. gradient
        opt.step()                                   # 4. step
    return model.cpu()


def least_squares(z, targets):
    """Same model, closed form (Loss Functions and Least Squares lesson): a check for the loop."""
    t = targets.reshape(len(targets), -1).to(torch.float64)
    a = torch.cat([z, torch.ones(len(z), 1, dtype=torch.float64)], dim=1)
    sol = torch.linalg.lstsq(a, t).solution
    model = nn.Linear(z.shape[1], t.shape[1], dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(sol[:-1].T), model.bias.copy_(sol[-1])
    return model


@torch.no_grad()
def scores(model, z):
    return model(z).numpy().squeeze(-1) if model.out_features == 1 else model(z).numpy()


def predict_binary(s, cut=0.5):
    return (s > cut).astype(np.int64)


def predict_class(s):
    return s.argmax(axis=1)


def accuracy(pred, label):
    return float((pred == label).mean())


def confusion(pred, label):
    """Binary confusion counts: rows = truth, columns = prediction."""
    return {"tp": int(((pred == 1) & (label == 1)).sum()), "fn": int(((pred == 0) & (label == 1)).sum()),
            "fp": int(((pred == 1) & (label == 0)).sum()), "tn": int(((pred == 0) & (label == 0)).sum())}


def majority_class(label):
    """The baseline classifier: always answer the most common label of the fitting set."""
    return int(np.bincount(label).argmax())


def raw_line(model, scaler):
    """The score in original units: s = w_raw · x + b_raw."""
    w = model.weight.detach().numpy()[0] / scaler.std
    b = float(model.bias.detach().numpy()[0] - (w * scaler.mean).sum())
    return w, b
