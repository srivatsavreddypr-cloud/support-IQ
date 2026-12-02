"""Offline inference using the same artifact contract as the API."""
import joblib
from ml.constant.training_pipeline import ROOT

class PredictionPipeline:
    def __init__(self, model_path=ROOT / 'artifacts' / 'intent.joblib'):
        # Load only artifacts produced by trusted training code.
        self.artifact = joblib.load(model_path)

    def predict(self, texts):
        if not isinstance(texts, list) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('Provide a nonempty list of nonblank texts')
        a = self.artifact
        probabilities = a['model'].predict_proba(texts)
        results = []
        for row in probabilities:
            index = int(row.argmax())
            results.append({'intent': a['labels'][int(a['model'].classes_[index])], 'confidence': float(row[index]), 'accepted': bool(row[index] >= a['threshold'])})
        return results
