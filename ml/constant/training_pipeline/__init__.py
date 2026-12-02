from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PIPELINE_NAME = "SupportIQIntent"
SEED = 42
TEXT_COLUMN = "text"
TARGET_COLUMN = "category"
MODEL_NAMES = ("Naive Bayes", "Logistic Regression", "Linear SVM", "K-Nearest Neighbors", "Decision Tree", "Random Forest", "XGBoost", "LightGBM")
