from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataIngestionArtifact:
    train_file_path: Path
    test_file_path: Path
    provenance_path: Path

@dataclass(frozen=True)
class DataValidationArtifact:
    valid_train_file_path: Path
    valid_test_file_path: Path
    report_path: Path
    validation_status: bool = True

@dataclass(frozen=True)
class DataTransformationArtifact:
    transformed_data_path: Path
    label_encoder_path: Path

@dataclass(frozen=True)
class ModelTrainerArtifact:
    trained_model_file_path: Path
    report_path: Path
    selected_model: str
    test_macro_f1: float
