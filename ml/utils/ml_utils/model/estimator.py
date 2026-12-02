from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from ml.components.data_transformation import feature_steps
from ml.constant.training_pipeline import SEED

def make_model(name, trial, seed=SEED):
    c = trial.suggest_float('C', .3, 8, log=True) if name in ['Logistic Regression', 'Linear SVM'] else 1
    models = {
        'Naive Bayes': lambda: MultinomialNB(alpha=trial.suggest_float('alpha', .01, 1, log=True)),
        'Logistic Regression': lambda: LogisticRegression(C=c, max_iter=500, random_state=seed),
        'Linear SVM': lambda: LinearSVC(C=c, random_state=seed),
        'K-Nearest Neighbors': lambda: KNeighborsClassifier(n_neighbors=trial.suggest_int('neighbors', 3, 9, step=2), metric='cosine', algorithm='brute'),
        'Decision Tree': lambda: DecisionTreeClassifier(max_depth=trial.suggest_int('depth', 15, 45), random_state=seed),
        'Random Forest': lambda: RandomForestClassifier(n_estimators=120, max_depth=trial.suggest_int('depth', 20, 60), n_jobs=4, random_state=seed),
    }
    if name == 'XGBoost':
        from xgboost import XGBClassifier
        estimator = XGBClassifier(n_estimators=45, max_depth=trial.suggest_int('depth', 3, 6), learning_rate=.12, n_jobs=4, random_state=seed)
    elif name == 'LightGBM':
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(n_estimators=65, num_leaves=trial.suggest_int('leaves', 15, 40), verbosity=-1, n_jobs=4, random_state=seed)
    else:
        estimator = models[name]()
    return Pipeline(feature_steps(name, seed) + [('classifier', estimator)])
