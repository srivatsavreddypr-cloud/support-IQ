import platform
import time
import joblib
import numpy as np
import optuna
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from ml.utils.ml_utils.model.estimator import make_model
from ml.metrics import classification_metrics, calibration_error, choose_threshold
from ml.utils.main_utils.utils import save_json, save_object
from ml.entity.artifact_entity import ModelTrainerArtifact

class ModelTrainer:
    def __init__(self, data_transformation_artifact, model_trainer_config):
        self.artifact = data_transformation_artifact
        self.config = model_trainer_config

    def initiate_model_trainer(self):
        config = self.config.training_pipeline_config
        data = joblib.load(self.artifact.transformed_data_path)
        encoder = joblib.load(self.artifact.label_encoder_path)
        xfit, xval, xcal, xtest = (data[k] for k in ('xfit', 'xval', 'xcal', 'xtest'))
        yfit, yval, ycal, ytest = (data[k] for k in ('yfit', 'yval', 'ycal', 'ytest'))
        names = config.models
        runs, fitted, errors = [], {}, []
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        for name in names:
            start = time.perf_counter()
            try:
                def objective(trial):
                    p = make_model(name, trial, config.seed)
                    p.fit(xfit, yfit)
                    return classification_metrics(yval, p.predict(xval))['macro_f1']
                study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=config.seed))
                study.optimize(objective, n_trials=config.trials)
                model = make_model(name, optuna.trial.FixedTrial(study.best_params), config.seed)
                model.fit(xfit + xval, np.concatenate([yfit, yval]))
                fitted[name] = model
                runs.append({'name': name, 'family': 'Classical ML', 'validation_macro_f1': study.best_value, 'parameters': study.best_params, 'training_seconds': round(time.perf_counter()-start, 2), 'status': 'trained', 'representation': 'TF-IDF → SVD (96)' if name in ['XGBoost','LightGBM'] else 'TF-IDF (1–2 grams)'})
                print(name, round(study.best_value, 4), flush=True)
            except (ImportError, OSError, RuntimeError) as exc:
                errors.append({'name': name, 'error': str(exc), 'status': 'unavailable'})
                print(name, str(exc), flush=True)
        if not runs:
            raise RuntimeError('No model could be trained')
        winner = max(runs, key=lambda r: r['validation_macro_f1'])['name']
        # sklearn 1.6+ freezing avoids training on the calibration set.
        try:
            from sklearn.frozen import FrozenEstimator
            calibrated = CalibratedClassifierCV(FrozenEstimator(fitted[winner]), method='sigmoid')
        except ImportError:
            calibrated = CalibratedClassifierCV(fitted[winner], method='sigmoid', cv='prefit')
        # Separate threshold-selection data from probability calibration data.
        xprob, xthreshold, yprob, ythreshold = train_test_split(xcal, ycal, test_size=.5, stratify=ycal, random_state=config.seed)
        calibrated.fit(xprob, yprob)
        threshold = choose_threshold(ythreshold, calibrated.predict_proba(xthreshold), calibrated.classes_)
        bundle = {'model': calibrated, 'labels': encoder.classes_.tolist(), 'name': winner, 'threshold': threshold['threshold'], 'dataset': config.dataset_name}
        for run in runs:
            model = fitted[run['name']]
            start = time.perf_counter()
            predictions = model.predict(xtest)
            latencies = []
            for text in xtest[:100]:
                start = time.perf_counter(); model.predict([text]); latencies.append((time.perf_counter()-start)*1000)
            run.update(classification_metrics(ytest, predictions))
            run.update({'latency_p50_ms': round(float(np.percentile(latencies,50)), 3), 'latency_p95_ms': round(float(np.percentile(latencies,95)), 3), 'test_samples': len(xtest), 'selected': run['name']==winner})
        probabilities = calibrated.predict_proba(xtest)
        pred = calibrated.classes_[probabilities.argmax(axis=1)]
        selected = {**classification_metrics(ytest, pred), 'ece': calibration_error(ytest, probabilities, calibrated.classes_), 'threshold_selection': threshold, 'report': classification_report(ytest,pred,labels=np.arange(len(encoder.classes_)),target_names=encoder.classes_,zero_division=0,output_dict=True)}
        matrix = confusion_matrix(ytest,pred,labels=np.arange(len(encoder.classes_)))
        pairs = sorted([(int(matrix[i,j]), encoder.classes_[i], encoder.classes_[j]) for i in range(len(matrix)) for j in range(len(matrix)) if i!=j], reverse=True)[:12]
        result = {'dataset':config.dataset_name, 'seed':config.seed, 'hardware':platform.machine(), 'train_samples':len(xfit), 'validation_samples':len(xval), 'calibration_and_threshold_samples':len(xcal), 'test_samples':len(xtest), 'selection_rule':'Validation macro-F1; test never used to choose winner', 'trials_per_model':config.trials, 'winner':winner, 'runs':runs, 'errors':errors, 'calibrated_winner':selected, 'confusions':[{'count':n,'actual':a,'predicted':p} for n,a,p in pairs], 'limitations':['Single seed; confidence intervals and repeated seeds required for publication.', 'Small calibration and threshold sets; abstention precision is a validation estimate, not a guarantee.', 'TF-IDF/SVD comparison; pretrained sentence-embedding classical comparison is a separate experiment.']}
        run_model = self.config.output_dir / 'intent.joblib'
        run_report = self.config.output_dir / 'classical.json'
        save_object(self.config.output_dir / "preprocessor.joblib", fitted[winner][:-1])
        save_object(run_model, bundle)
        save_json(run_report, result)
        # Publish only after training and evaluation complete successfully.
        save_json(config.report_path, result)
        save_object(config.model_path, bundle)
        print('Selected:',winner, 'Calibrated test:',selected['macro_f1'], flush=True)

        return ModelTrainerArtifact(run_model, run_report, winner, selected['macro_f1'])
