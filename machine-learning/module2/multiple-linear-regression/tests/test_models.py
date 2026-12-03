import torch

from src.models import build_model, count_parameters
from src.train import train_model


def test_shapes_and_parameter_counts():
    x = torch.rand(7, 8)
    assert build_model("baseline_mean")(x).shape == (7, 1)
    assert count_parameters(build_model("baseline_mean")) == 0
    assert count_parameters(build_model("income_only")) == 2
    model = build_model("multiple")
    assert model(x).shape == (7, 1)
    assert count_parameters(model) == 9           # 8 weights + 1 bias; mean/std are not learned


def test_scaler_uses_the_data_it_is_given():
    x = torch.randn(500, 8) * torch.arange(1, 9) + 100
    model = build_model("multiple").fit_scaler(x)
    z = (x - model.mean) / model.std
    assert torch.allclose(z.mean(0), torch.zeros(8), atol=1e-4)
    assert torch.allclose(z.std(0), torch.ones(8), atol=1e-4)


def test_training_recovers_known_weights_and_raw_conversion():
    torch.manual_seed(0)
    x = torch.randn(400, 3) * torch.tensor([1.0, 10.0, 100.0]) + torch.tensor([0.0, 5.0, -50.0])
    true_w = torch.tensor([2.0, -0.3, 0.01])
    y = (x @ true_w + 1.5).unsqueeze(1)
    model = build_model("multiple", n_features=3).fit_scaler(x)
    history = train_model(model, x, y, lr=0.1, epochs=1000)
    assert history[-1] < 1e-6
    a, c = model.raw_weights()
    assert torch.allclose(a, true_w, atol=1e-3)
    assert abs(c - 1.5) < 1e-2
