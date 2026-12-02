"""Post-selection CV, learning curve, and bootstrap uncertainty audit."""
import json,sys
from pathlib import Path
import joblib,numpy as np,optuna
from sklearn.model_selection import StratifiedKFold,cross_val_score,learning_curve
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from ml.data import load
from ml.train_classical import make_model
(texts,labels),(test,testlabels)=load()
a=joblib.load(root/'artifacts'/'intent.joblib');report=json.loads((root/'reports'/'classical.json').read_text())
run=next(r for r in report['runs'] if r['name']==report['winner'])
model=make_model(run['name'],optuna.trial.FixedTrial(run['parameters']))
classes=a['labels'];y=np.array([classes.index(l) for l in labels]);yt=np.array([classes.index(l) for l in testlabels])
folds=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
cv=cross_val_score(model,texts,y,cv=folds,scoring='f1_macro',n_jobs=1)
sizes,train,validation=learning_curve(model,texts,y,cv=folds,train_sizes=[.2,.4,.7,1.0],scoring='f1_macro',shuffle=True,random_state=42,n_jobs=1)
pred=a['model'].predict(test);rng=np.random.default_rng(42);scores=[]
for _ in range(300):
    indices=rng.integers(0,len(test),len(test));scores.append(f1_score(yt[indices],pred[indices],average='macro',zero_division=0))
result={'kind':'Post-selection audit','cv_folds':3,'cv_macro_f1':cv.tolist(),'cv_mean':float(cv.mean()),'learning_curve':[{'train_size':int(n),'training_macro_f1':float(t.mean()),'validation_macro_f1':float(v.mean())} for n,t,v in zip(sizes,train,validation)],'test_bootstrap':{'iterations':300,'macro_f1_95_percentile_interval':np.percentile(scores,[2.5,97.5]).tolist()},'limitations':['Post-selection CV is descriptive, not nested cross-validation.','Bootstrap resamples test queries; it does not measure training-seed variability.']}
(root/'reports'/'classifier-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
