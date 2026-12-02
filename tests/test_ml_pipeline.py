import csv
import json
import joblib
import pytest
from ml.entity.config_entity import TrainingPipelineConfig, DataIngestionConfig, DataValidationConfig, DataTransformationConfig
from ml.components.data_ingestion import DataIngestion
from ml.components.data_validation import DataValidation
from ml.components.data_transformation import DataTransformation
from ml.exception.exception import SupportIQException
from ml.pipeline.training_pipeline import TrainingPipeline
from ml.pipeline.prediction_pipeline import PredictionPipeline


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['text', 'category'])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def config(tmp_path):
    for split, count in [('train', 100), ('test', 10)]:
        rows = [{'text': f'{label} {split} request number {i}', 'category': label}
                for label in ['transfer', 'cash', 'card'] for i in range(count)]
        write_csv(tmp_path / 'data' / f'{split}.csv', rows)
    return TrainingPipelineConfig(data_dir=tmp_path / 'data', artifact_root=tmp_path / 'runs',
                                  model_path=tmp_path / 'intent.joblib', report_path=tmp_path / 'report.json',
                                  trials=1, models=('Naive Bayes',))


def validate(config):
    ingestion = DataIngestion(DataIngestionConfig(config)).initiate_data_ingestion()
    return DataValidation(ingestion, DataValidationConfig(config)).initiate_data_validation()


def test_complete_pipeline_preserves_backend_contract(config, monkeypatch):
    artifact = TrainingPipeline(config).run_pipeline()
    assert artifact.trained_model_file_path.exists()
    assert (artifact.trained_model_file_path.parent / 'preprocessor.joblib').exists()
    bundle = joblib.load(config.model_path)
    assert {'model', 'labels', 'name', 'threshold', 'dataset'} <= bundle.keys()
    result = PredictionPipeline(config.model_path).predict(['cash request'])[0]
    assert result['intent'] == 'cash'
    from supportiq import intent
    monkeypatch.setattr(intent, 'ROOT', config.model_path.parent.parent)
    service = intent.IntentService.__new__(intent.IntentService)
    service.artifact = bundle
    assert service.predict('cash request')['intent'] == result['intent']
    assert json.loads((config.artifact_dir / 'status.json').read_text())['status'] == 'completed'
    assert json.loads(config.report_path.read_text())['winner'] == 'Naive Bayes'


def test_splits_are_disjoint_and_reproducible(config):
    validated = validate(config)
    first = DataTransformation(validated, DataTransformationConfig(config)).initiate_data_transformation()
    data = joblib.load(first.transformed_data_path)
    sets = [set(data[k]) for k in ('xfit', 'xval', 'xcal', 'xtest')]
    for i, a in enumerate(sets):
        for b in sets[i+1:]: assert not a & b
    second = DataTransformation(validated, DataTransformationConfig(config)).initiate_data_transformation()
    assert joblib.load(second.transformed_data_path)['xfit'] == data['xfit']


@pytest.mark.parametrize('invalid', ['unknown_label', 'blank_text', 'conflicting_label', 'missing_column'])
def test_validation_failure_does_not_replace_live_model(config, invalid):
    config.model_path.write_bytes(b'existing model must survive')
    if invalid == 'missing_column':
        (config.data_dir / 'test.csv').write_text('wrong,category\nhello,card\n')
    else:
        row = {'text': 'new test', 'category': 'card'}
        if invalid == 'unknown_label': row['category'] = 'unseen'
        if invalid == 'blank_text': row['text'] = ' '
        if invalid == 'conflicting_label': row['text'] = 'cash train request number 0'
        write_csv(config.data_dir / 'test.csv', [row])
    with pytest.raises(SupportIQException) as caught:
        TrainingPipeline(config).run_pipeline()
    assert caught.value.stage == 'data_validation'
    assert config.model_path.read_bytes() == b'existing model must survive'
    report = json.loads((config.artifact_dir / 'data_validation' / 'report.json').read_text())
    assert report['valid'] is False and report['errors']


def test_preprocessing_does_not_learn_held_out_vocabulary():
    import optuna
    from ml.train_classical import make_model
    model = make_model('Naive Bayes', optuna.trial.FixedTrial({'alpha': .1}))
    model.fit(['card blocked', 'card blocked', 'cash missing', 'cash missing'], [0, 0, 1, 1])
    model.predict(['secretvalidationtoken'])
    assert 'secretvalidationtoken' not in model['tfidf'].vocabulary_


def test_invalid_configuration():
    with pytest.raises(ValueError): TrainingPipelineConfig(trials=0)
    with pytest.raises(ValueError): TrainingPipelineConfig(models=('unknown',))
