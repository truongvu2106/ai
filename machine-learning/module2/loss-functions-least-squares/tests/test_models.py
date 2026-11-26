import numpy as np
import torch

from src.models import build_model, count_parameters, least_squares, make_loss
from src.train import add_typos, constant_losses, train_model


def test_shapes_and_parameter_counts():
    assert build_model(1)(torch.rand(5, 1)).shape == (5, 1)
    assert count_parameters(build_model(1)) == 2
    assert count_parameters(build_model(8)) == 9


def test_losses_match_their_formulas():
    y_hat, y = torch.tensor([[0.0], [1.0], [4.0]]), torch.tensor([[0.5], [1.0], [1.0]])
    r = (y_hat - y).flatten()
    assert torch.isclose(make_loss("mse")(y_hat, y), (r ** 2).mean())
    assert torch.isclose(make_loss("mae")(y_hat, y), r.abs().mean())
    huber = torch.where(r.abs() < 1, 0.5 * r ** 2, r.abs() - 0.5).mean()
    assert torch.isclose(make_loss("huber")(y_hat, y), huber)


def test_best_constant_is_mean_for_mse_and_median_for_mae():
    y = np.array([1.0, 2.0, 3.0, 4.0, 40.0])
    grid = np.linspace(0, 50, 50001)
    mse, mae = constant_losses(y, grid)
    assert abs(grid[mse.argmin()] - y.mean()) < 1e-3
    assert abs(grid[mae.argmin()] - np.median(y)) < 1e-3


def test_closed_form_equals_gradient_descent():
    torch.manual_seed(0)
    x = torch.randn(300, 3) * torch.tensor([1.0, 5.0, 20.0])
    y = (x @ torch.tensor([1.0, -0.2, 0.05]) + 0.7 + 0.1 * torch.randn(300)).unsqueeze(1)
    theta = least_squares(x, y)
    model = build_model(3).fit_scaler(x)
    train_model(model, x, y, "mse", lr=0.1, epochs=1000)
    a, c = model.raw_weights()
    assert torch.allclose(a.double(), theta[:-1], atol=1e-4)
    assert abs(c - float(theta[-1])) < 1e-3
    # the residual is orthogonal to every column (and to the column of ones)
    ones = torch.cat([x.double(), torch.ones(300, 1, dtype=torch.float64)], 1)
    r = y.double().flatten() - ones @ theta
    assert (ones.T @ r).abs().max() < 1e-8


def test_typos_hit_one_percent_of_rows():
    y = torch.ones(1000, 1)
    y_bad, rows = add_typos(y)
    assert len(rows) == 10 and float(y_bad.sum()) == 990 + 10 * 10
