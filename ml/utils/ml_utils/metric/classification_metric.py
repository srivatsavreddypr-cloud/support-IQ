import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def calibration_error(y, probabilities, classes, bins=10):
    confidence = probabilities.max(axis=1)
    correct = np.asarray(classes)[probabilities.argmax(axis=1)] == np.asarray(y)
    total = 0.0
    for lower in np.linspace(0, 1, bins, endpoint=False):
        mask = (confidence > lower) & (confidence <= lower + 1 / bins)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)

def classification_metrics(y, pred):
    return {'accuracy': float(accuracy_score(y, pred)), 'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0))}

def choose_threshold(y, p, classes, target_precision=.9):
    correct = np.asarray(classes)[p.argmax(axis=1)] == np.asarray(y)
    best = {'threshold': .99, 'coverage': 0.0, 'precision': None}
    for threshold in np.linspace(.2, .99, 80):
        accepted = p.max(axis=1) >= threshold
        if accepted.sum() >= 20 and correct[accepted].mean() >= target_precision:
            best = {'threshold': float(threshold), 'coverage': float(accepted.mean()), 'precision': float(correct[accepted].mean())}
            break
    return best
