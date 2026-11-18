from pathlib import Path
import json
import pandas as pd
import torch

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"
ARTIFACT = BASE / "artifacts" / "customer_classifier_pipeline.pt"


def _summary():
    return json.loads((OUT / "pipeline_summary.json").read_text(encoding="utf-8"))


def test_dataset_and_split_sizes():
    summary = _summary()
    assert summary["dataset_rows"] == 180
    assert summary["split_sizes"] == {"train": 126, "validation": 27, "test": 27}
    df = pd.read_csv(OUT / "customer_pipeline_dataset.csv")
    assert len(df) == 180
    assert df["split"].value_counts().to_dict() == {"train": 126, "validation": 27, "test": 27}


def test_all_three_classes_are_present_in_each_split():
    df = pd.read_csv(OUT / "customer_pipeline_dataset.csv")
    for split_name in ("train", "validation", "test"):
        assert set(df.loc[df["split"] == split_name, "customer_segment"]) == {
            "Occasional", "Regular", "High-value"
        }


def test_training_and_test_outputs_are_finite():
    summary = _summary()
    for key in ("best_validation_loss", "test_loss", "test_accuracy"):
        assert isinstance(summary[key], (int, float))
        assert pd.notna(summary[key])
    assert 0.0 <= summary["test_accuracy"] <= 1.0
    assert summary["best_epoch"] >= 1


def test_saved_artifact_contains_preprocessing_and_weights():
    assert ARTIFACT.exists()
    artifact = torch.load(ARTIFACT, map_location="cpu", weights_only=True)
    assert artifact["feature_columns"] == ["monthly_visit_score", "spending_score"]
    assert len(artifact["class_names"]) == 3
    assert artifact["normalization_mean"].shape == (2,)
    assert artifact["normalization_std"].shape == (2,)
    assert "network.0.weight" in artifact["model_state_dict"]
