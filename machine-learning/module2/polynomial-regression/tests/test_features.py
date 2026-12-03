"""Polynomial features, shapes and parameter counts."""
import torch

from src.features import Standardizer, n_poly_columns, poly_features, poly_features_multi, poly_terms
from src.models import build_model, count_parameters, least_squares, predict


def test_poly_features_one_column():
    x = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64)
    p = poly_features(x, 3)
    assert p.shape == (3, 3)
    assert torch.equal(p[1], torch.tensor([2.0, 4.0, 8.0], dtype=torch.float64))


def test_multi_matches_sklearn_order():
    x = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=torch.float64)
    p = poly_features_multi(x, 2)                       # [a, b, a², ab, b²], like PolynomialFeatures(2) without the 1
    assert torch.equal(p[2], torch.tensor([4.0, 5.0, 16.0, 20.0, 25.0], dtype=torch.float64))
    assert poly_terms(2, 2) == [(0,), (1,), (0, 0), (0, 1), (1, 1)]


def test_column_counts():
    assert [n_poly_columns(8, d) for d in (1, 2, 3, 4)] == [9, 45, 165, 495]
    x = torch.randn(10, 8, dtype=torch.float64)
    assert poly_features_multi(x, 3).shape == (10, 164)


def test_model_is_still_linear():
    model = build_model(5)
    assert count_parameters(model) == 6                  # 5 weights + 1 bias
    assert model(torch.zeros(4, 5, dtype=torch.float64)).shape == (4, 1)


def test_least_squares_recovers_a_cubic():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(200, 1, generator=g, dtype=torch.float64) * 4 - 2
    y = 1.0 - 2.0 * x + 0.5 * x ** 3
    z = Standardizer().fit(x).transform(x)
    theta = least_squares(poly_features(z, 3), y)
    assert torch.allclose(predict(theta, poly_features(z, 3)), y, atol=1e-9)
