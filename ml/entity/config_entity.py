from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from ml.constant.training_pipeline import ROOT, SEED, MODEL_NAMES

@dataclass
class TrainingPipelineConfig:
    data_dir: Path = ROOT / "data" / "banking77"
    artifact_root: Path = ROOT / "artifacts" / "training"
    model_path: Path = ROOT / "artifacts" / "intent.joblib"
    report_path: Path = ROOT / "reports" / "classical.json"
    dataset_name: str = "BANKING77"
    trials: int = 3
    models: tuple = MODEL_NAMES
    seed: int = SEED
    run_id: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8])

    def __post_init__(self):
        for name in ("data_dir", "artifact_root", "model_path", "report_path"):
            setattr(self, name, Path(getattr(self, name)))
        if self.trials < 1:
            raise ValueError("trials must be at least 1")
        if not self.models or set(self.models) - set(MODEL_NAMES):
            raise ValueError("Select at least one supported model family")

    @property
    def artifact_dir(self):
        return self.artifact_root / self.run_id

@dataclass
class DataIngestionConfig:
    training_pipeline_config: TrainingPipelineConfig
    @property
    def output_dir(self): return self.training_pipeline_config.artifact_dir / "data_ingestion"

@dataclass
class DataValidationConfig:
    training_pipeline_config: TrainingPipelineConfig
    @property
    def report_path(self): return self.training_pipeline_config.artifact_dir / "data_validation" / "report.json"

@dataclass
class DataTransformationConfig:
    training_pipeline_config: TrainingPipelineConfig
    @property
    def output_dir(self): return self.training_pipeline_config.artifact_dir / "data_transformation"

@dataclass
class ModelTrainerConfig:
    training_pipeline_config: TrainingPipelineConfig
    @property
    def output_dir(self): return self.training_pipeline_config.artifact_dir / "model_trainer"
