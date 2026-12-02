import joblib
import numpy as np
from .config import ROOT

class IntentService:
    def __init__(self):
        path=ROOT/'artifacts'/'intent.joblib'
        self.artifact=joblib.load(path) if path.exists() else None
    def predict(self,text):
        if self.artifact is None:
            return {'intent':'unavailable','confidence':None,'accepted':False,'threshold':None,'model':'No trained artifact','alternatives':[]}
        a=self.artifact;probs=a['model'].predict_proba([text])[0];order=np.argsort(-probs)[:3]
        alternatives=[{'intent':a['labels'][int(a['model'].classes_[i])],'confidence':round(float(probs[i]),4)} for i in order]
        return {**alternatives[0],'accepted':bool(probs[order[0]]>=a['threshold']),'threshold':a['threshold'],'model':a['name']+' · sigmoid calibrated','alternatives':alternatives}
