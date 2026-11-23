import torch

from src.models import MODEL_NAMES, build_model, count_parameters
from src.train import train_model


def test_shapes_and_parameter_counts():
    x = torch.rand(7, 1)
    expected = {"baseline_mean": 0, "linear": 2, "linear_no_bias": 1}
    for name in MODEL_NAMES:
        model = build_model(name)
        assert model(x).shape == (7, 1)
        assert count_parameters(model) == expected[name]


def test_linear_starts_at_zero():
    model = build_model("linear")
    assert float(model.weight) == 0.0 and float(model.bias) == 0.0


def test_training_recovers_a_known_line():
    x = torch.linspace(0, 5, 200).unsqueeze(1)
    y = 0.5 * x + 1.0
    model = build_model("linear")
    history = train_model(model, x, y, lr=0.05, epochs=2000)
    assert history[-1] < history[0]
    assert abs(float(model.weight) - 0.5) < 1e-2
    assert abs(float(model.bias) - 1.0) < 1e-2
