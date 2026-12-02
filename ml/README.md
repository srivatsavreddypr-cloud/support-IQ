# SupportIQ ML package

The deployed classical intent classifier now follows the same component/entity/pipeline structure as the pharmacy Disease-Prediction project, adapted to text classification rather than symptom features.

```text
ml/
├── components/
│   ├── data_ingestion.py         # Snapshot train/test CSVs + SHA-256 provenance
│   ├── data_validation.py        # Schema, labels, missing values, overlap report
│   ├── data_transformation.py    # Label encoding, stratified splits, TF-IDF/SVD factories
│   └── model_trainer.py          # Optuna, winner selection, calibration, evaluation
├── constant/training_pipeline/  # Paths, seed, column names, model families
├── entity/
│   ├── config_entity.py          # Typed configuration for the run and each stage
│   └── artifact_entity.py        # Typed outputs passed between stages
├── exception/exception.py        # Stage-specific SupportIQException
├── logging/logger.py             # Per-run file logger
├── pipeline/
│   ├── training_pipeline.py      # Executes stages, logs status, propagates failures
│   └── prediction_pipeline.py    # Offline inference from the published bundle
├── utils/
│   ├── main_utils/utils.py       # CSV, JSON and atomic joblib persistence
│   └── ml_utils/
│       ├── model/estimator.py    # Eight model families and hyperparameters
│       └── metric/classification_metric.py
├── train_classical.py            # Existing CLI delegates to TrainingPipeline
├── data.py                       # Shared BANKING77 downloader for existing experiments
├── metrics.py                    # Compatibility imports for existing experiments
├── train_neural.py               # Existing neural experiments retained
├── train_transformer.py          # Existing Transformer/LoRA experiments retained
└── finetune_generator.py         # Existing generation fine-tuning retained
```

## Run

From the project root, use the existing virtual environment:

```sh
.venv/bin/python -m ml.train_classical --trials 3
```

This preserves the previous command and its eight model choices. The default data source remains the original BANKING77 train/test split; if missing, the existing downloader retrieves it. Training publishes `artifacts/intent.joblib` and `reports/classical.json`, the same paths and formats consumed by the backend and dashboard. Existing model files are not rewritten just by importing the package.

For a separate experiment without replacing the application's model/report:

```sh
.venv/bin/python -m ml.train_classical --trials 1 --models "Naive Bayes" --output-dir artifacts/experiment
```

Supply `--data-dir /path/to/data` for local `train.csv` and `test.csv`, each with `text,category` columns. Custom datasets are never downloaded automatically. At least two classes and 20 training examples per class are required; very small datasets may still fail stratified calibration splitting and are unsuitable for estimating thresholds reliably. When `--data-dir` is provided, the directory name is used as the dataset label in the report; programmatic callers can set `dataset_name`.

## Stage behavior

1. **Ingestion** preserves the official train/test split, snapshots the files and records hashes. Each run gets a UTC timestamp plus unique suffix under `artifacts/training/`.
2. **Validation** checks required columns, nonblank values, sample counts, known test labels and conflicting labels for identical normalized texts. Failures produce a report and stop the pipeline. Exact normalized train/test overlap is reported as a warning; official splits are preserved. This is dataset validation, not a claim that production drift has been measured.
3. **Transformation** creates reproducible 70% fit / 15% validation / 15% calibration partitions from the training split, fits the label encoder and saves the partitions. TF-IDF and optional SVD are created here as fresh unfitted steps; they are fitted *inside each trial's sklearn pipeline* only on its training data. Precomputing one vocabulary on all splits would leak held-out information.
4. **Training** tunes eight supported families, selects by validation macro-F1, refits on fit+validation, and divides calibration data again into probability-calibration and threshold-selection subsets. The official test split is evaluated only after selection. The complete calibrated raw-text pipeline, label list, model name and threshold are saved together. A separate fitted `preprocessor.joblib` is saved in the run's trainer folder for inspection; inference should use the complete `intent.joblib` bundle.

Each run contains `training.log`, `status.json`, stage outputs, the selected model and a report. Failed validation/training does not publish a replacement model. Joblib model publication uses atomic file replacement. Reports and models are separate files, not a multi-file database transaction. Only load trusted joblib artifacts.

## Python API

```python
from ml.entity.config_entity import TrainingPipelineConfig
from ml.pipeline.training_pipeline import TrainingPipeline
from ml.pipeline.prediction_pipeline import PredictionPipeline

# Explicitly run training (not required just to use an existing model).
artifact = TrainingPipeline(TrainingPipelineConfig(trials=1, models=("Naive Bayes",))).run_pipeline()
predictions = PredictionPipeline(artifact.trained_model_file_path).predict(["My card is missing"])
```

## Verification

```sh
.venv/bin/python -m pytest tests/test_ml_pipeline.py -q
.venv/bin/python -m pytest tests -q
```

Pipeline tests use temporary synthetic CSVs and outputs, covering complete training/inference, the backend artifact contract, deterministic disjoint partitions, invalid schemas/labels/text, failure preservation and vocabulary isolation. Synthetic metrics are not BANKING77 benchmark results. Existing trained artifacts and historical reports are preserved during tests.
