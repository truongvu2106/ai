"""Train Linear Regression with PyTorch and save every number the lesson talks about.

    python -m src.train

Writes outputs/results.json, outputs/history.npz and outputs/models/*.pt.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from .config import (EPOCHS, HISTORY_PATH, LR, LR_BIG_EPOCHS, LR_TOO_BIG, MODELS_DIR, OUTPUT_DIR, PRICE_CAP,
                     PRICE_UNIT, RESULTS_PATH, SNAPSHOTS, get_device, set_seed)
from .data import load_dataframe, load_split, same_income_groups
from .models import build_model, count_parameters


def train_model(model, x, y, lr=LR, epochs=EPOCHS):
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()          # forget the previous step's gradients
        y_hat = model(x)               # 1. predict
        loss = loss_fn(y_hat, y)       # 2. measure the miss (MSE)
        loss.backward()                # 3. gradient: which way to turn each knob
        optimizer.step()               # 4. turn the knobs a little
        history.append(loss.item())
    return history


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """MSE in model units ($100k squared); MAE and RMSE in dollars; R squared."""
    err = (model(x) - y).flatten()
    mse = float((err ** 2).mean())
    r2 = 1.0 - float((err ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"mse": mse, "mae": float(err.abs().mean()) * PRICE_UNIT, "rmse": mse ** 0.5 * PRICE_UNIT, "r2": r2}


@torch.no_grad()
def predict(model: nn.Module, income_usd: float) -> float:
    """Predicted median house value in dollars for a median income in dollars."""
    device = next(iter(model.parameters()), torch.zeros(1)).device
    x = torch.tensor([[income_usd / 10_000]], dtype=torch.float32, device=device)
    return float(model(x)) * PRICE_UNIT


def params(model: nn.Module) -> tuple[float, float]:
    w = model.weight.item()
    b = model.bias.item() if model.bias is not None else 0.0
    return w, b


def main() -> None:
    set_seed()
    torch.set_num_threads(1)   # tensors this small train faster on one CPU thread
    device = get_device(verbose=True)
    df = load_dataframe()
    x_train, y_train, x_test, y_test = load_split(device)   # shape [16512, 1] and [4128, 1]
    print(f"train {tuple(x_train.shape)}  test {tuple(x_test.shape)}")

    # Baseline: always guess the average price.
    baseline = build_model("baseline_mean").to(device).fit(y_train)

    # Linear Regression: y_hat = w * x + b
    model = build_model("linear").to(device)
    start = time.perf_counter()
    history = train_model(model, x_train, y_train)
    seconds = time.perf_counter() - start
    w, b = params(model)
    print(f"w = {w:.4f}, b = {b:.4f}, trained in {seconds:.2f} s")
    price = predict(model, 80_000)                           # income $80k
    print(f"Income $80,000 -> predicted price ${price:,.0f}")

    # The same answer in closed form (what scikit-learn's LinearRegression computes).
    xs, ys = x_train.cpu().numpy().ravel(), y_train.cpu().numpy().ravel()
    w_cf, b_cf = np.polyfit(xs, ys, 1)

    # The line while it learns: full-batch gradient descent is deterministic,
    # so training again for k steps gives the line after step k.
    snaps = []
    for k in SNAPSHOTS:
        m = build_model("linear").to(device)
        train_model(m, x_train, y_train, epochs=k)
        snaps.append((k, *params(m)))

    # Step too long: the loss explodes.
    big = build_model("linear").to(device)
    history_big = train_model(big, x_train, y_train, lr=LR_TOO_BIG, epochs=LR_BIG_EPOCHS)

    # Challenge model: a line forced through zero.
    no_bias = build_model("linear_no_bias").to(device)
    train_model(no_bias, x_train, y_train)

    # Lines picked by hand in the video, scored on the test set.
    hand = []
    for hw, hb in ((0.6, 0.0), (0.3, 1.0)):
        m = build_model("linear").to(device)
        with torch.no_grad():
            m.weight.fill_(hw)
            m.bias.fill_(hb)
        hand.append({"w": hw, "b": hb, "test_mse": evaluate(m, x_test, y_test)["mse"]})

    # Where the straight line fails.
    test_lin = evaluate(model, x_test, y_test)
    capped = (y_test >= (PRICE_CAP - 1) / PRICE_UNIT).flatten()   # float32-safe test for the $500,001 cap
    err = ((model(x_test) - y_test).abs().flatten() * PRICE_UNIT).detach()
    groups = same_income_groups(df)

    results = {
        "data": {
            "n_total": len(df), "n_train": len(x_train), "n_test": len(x_test),
            "n_capped": int((df["median_house_value"] >= PRICE_CAP).sum()), "n_capped_test": int(capped.sum()),
            "cap_dollars": PRICE_CAP, "income_min": float(df["median_income"].min() * 10_000),
            "income_max": float(df["median_income"].max() * 10_000),
        },
        "model": {"w": w, "b": b, "n_params": count_parameters(model), "test_mse": test_lin["mse"]},
        "closed_form": {"w": float(w_cf), "b": float(b_cf)},
        "metrics": {
            "linear": {k: test_lin[k] for k in ("mae", "rmse", "r2")},
            "baseline": {k: v for k, v in evaluate(baseline, x_test, y_test).items() if k != "mse"},
            "linear_no_bias": {**evaluate(no_bias, x_test, y_test), "w": params(no_bias)[0]},
        },
        "hand_lines": hand,
        "predictions": {
            "income_80k": price, "income_40k": predict(model, 40_000),
            "income_150k": predict(model, 150_000),
        },
        "failure": {
            "mae_capped": float(err[capped].mean()), "mae_other": float(err[~capped].mean()),
            "inland_40k": float(groups["INLAND"]["median_house_value"].median()),
            "near_bay_40k": float(groups["NEAR BAY"]["median_house_value"].median()),
            "n_inland_40k": len(groups["INLAND"]), "n_near_bay_40k": len(groups["NEAR BAY"]),
        },
        "training": {
            "lr": LR, "steps": EPOCHS, "seconds": seconds, "device": device.type,
            "loss_first": history[0], "loss_last": evaluate(model, x_train, y_train)["mse"],
            "lr_big": LR_TOO_BIG, "lr_big_loss_10": history_big[10], "lr_big_loss_50": history_big[-1],
            "snapshots": [{"step": k, "w": sw, "b": sb} for k, sw, sb in snaps],
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(HISTORY_PATH, loss=np.array(history), loss_lr_big=np.array(history_big))
    for name, m in (("baseline_mean", baseline), ("linear", model), ("linear_no_bias", no_bias)):
        torch.save(m.state_dict(), MODELS_DIR / f"{name}.pt")

    print(f"Test MAE: line ${test_lin['mae']:,.0f} vs baseline ${results['metrics']['baseline']['mae']:,.0f}; "
          f"R^2 = {test_lin['r2']:.3f}")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
