"""Compatibility entry point: python -m ml.train_classical --trials 3."""
import argparse
from pathlib import Path
from ml.constant.training_pipeline import MODEL_NAMES
from ml.entity.config_entity import TrainingPipelineConfig
from ml.pipeline.training_pipeline import TrainingPipeline
from ml.utils.ml_utils.model.estimator import make_model  # compatibility for callers

def main():
    parser = argparse.ArgumentParser(description="Run SupportIQ's staged intent-training pipeline")
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--models', nargs='+', choices=MODEL_NAMES)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, help='Isolate checkpoints and reports from the live application')
    args = parser.parse_args()
    overrides = dict(trials=args.trials, models=tuple(args.models or MODEL_NAMES))
    if args.data_dir:
        overrides['data_dir'] = args.data_dir
        overrides['dataset_name'] = args.data_dir.resolve().name
    if args.output_dir:
        overrides.update(artifact_root=args.output_dir / 'training', model_path=args.output_dir / 'intent.joblib', report_path=args.output_dir / 'classical.json')
    artifact = TrainingPipeline(TrainingPipelineConfig(**overrides)).run_pipeline()
    print('Run artifact:', artifact.trained_model_file_path)

if __name__ == '__main__':
    main()
