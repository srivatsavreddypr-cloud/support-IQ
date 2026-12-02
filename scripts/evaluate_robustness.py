"""Evaluate fixed perturbations on held-out queries; never train on these outputs."""
import json,sys,random
from pathlib import Path
import joblib,numpy as np
from sklearn.metrics import f1_score,accuracy_score
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from ml.data import load
(_, _),(texts,labels)=load();artifact=joblib.load(root/'artifacts'/'intent.joblib')
y=np.array([artifact['labels'].index(l) for l in labels]);model=artifact['model']
variants={'original':texts,'uppercase':[t.upper() for t in texts],'polite_prefix':['Could you please help me? '+t for t in texts],'truncated':[" ".join(t.split()[:5]) for t in texts]}
results={}
for name,inputs in variants.items():
    p=model.predict_proba(inputs);pred=p.argmax(1);accepted=p.max(1)>=artifact['threshold']
    results[name]={'macro_f1':float(f1_score(y,pred,average='macro')),'accuracy':float(accuracy_score(y,pred)),'coverage':float(accepted.mean()),'accepted_accuracy':float((pred[accepted]==y[accepted]).mean()) if accepted.any() else None}
(root/'reports'/'robustness.json').write_text(json.dumps({'kind':'Fixed perturbation audit','model':artifact['name'],'results':results},indent=2))
print(json.dumps(results,indent=2))
