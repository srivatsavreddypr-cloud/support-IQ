from ml.components.data_ingestion import DataIngestion
from ml.components.data_validation import DataValidation
from ml.components.data_transformation import DataTransformation
from ml.components.model_trainer import ModelTrainer
from ml.entity.config_entity import (TrainingPipelineConfig, DataIngestionConfig, DataValidationConfig, DataTransformationConfig, ModelTrainerConfig)
from ml.logging.logger import get_logger
from ml.exception.exception import SupportIQException
from ml.utils.main_utils.utils import save_json

class TrainingPipeline:
    def __init__(self, config=None):
        self.config = config or TrainingPipelineConfig()

    def start_data_ingestion(self):
        return DataIngestion(DataIngestionConfig(self.config)).initiate_data_ingestion()

    def start_data_validation(self, artifact):
        return DataValidation(artifact, DataValidationConfig(self.config)).initiate_data_validation()

    def start_data_transformation(self, artifact):
        return DataTransformation(artifact, DataTransformationConfig(self.config)).initiate_data_transformation()

    def start_model_trainer(self, artifact):
        return ModelTrainer(artifact, ModelTrainerConfig(self.config)).initiate_model_trainer()

    def run_pipeline(self):
        logger = get_logger(self.config.artifact_dir / 'training.log')
        artifact = None
        stage = 'initialization'
        try:
            for stage in ('data_ingestion', 'data_validation', 'data_transformation', 'model_trainer'):
                logger.info('Starting %s', stage)
                method = getattr(self, 'start_' + stage)
                artifact = method() if artifact is None else method(artifact)
                logger.info('Completed %s', stage)
            save_json(self.config.artifact_dir / 'status.json', {'status': 'completed', 'model_path': str(artifact.trained_model_file_path)})
            return artifact
        except Exception as error:
            logger.exception('Failed %s', stage)
            save_json(self.config.artifact_dir / 'status.json', {'status': 'failed', 'stage': stage, 'error': str(error)})
            raise SupportIQException(stage, error) from error
        finally:
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)
