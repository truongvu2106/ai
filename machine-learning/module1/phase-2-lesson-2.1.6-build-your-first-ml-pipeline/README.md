# Lesson example — PyTorch Jupyter Notebook

## Run on Windows (CPU)

```powershell
cd lesson_example
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter lab
```

Open `notebooks/lesson_2_1_6_build_your_first_ml_pipeline.ipynb` and run all cells from top to bottom. The notebook is CPU compatible and does not require an NVIDIA GPU.

## Outputs

- `raw/customer_segments.csv`: source dataset used by the notebook.
- `outputs/customer_pipeline_dataset.csv`: rows plus their split assignment.
- `outputs/training_validation_curve.png`: learning curve.
- `outputs/test_confusion_matrix.png`: final test confusion matrix.
- `outputs/test_predictions.csv`: test predictions for review.
- `outputs/pipeline_summary.json`: experiment metrics and facts for the video project.
- `artifacts/customer_classifier_pipeline.pt`: model weights plus feature order, normalization statistics, label mapping, and model configuration.

## Run tests

Run the notebook first, then from `lesson_example`:

```powershell
pytest -q
```

The tests check split sizes, class coverage, finite metrics, and artifact contents.
