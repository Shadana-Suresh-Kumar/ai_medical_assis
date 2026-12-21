from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

TEST_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/xgb_risk_weighted.joblib")
TARGET_COL = "Diabetes_012"


def evaluate():
    test_df = pd.read_csv(TEST_PATH)
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].astype(int)

    model = joblib.load(MODEL_PATH)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    print("=== Held-Out Test Set Results (Weighted XGBoost) ===")
    print("Macro F1:", round(f1_score(y_test, preds, average="macro", zero_division=0), 4))
    print("Weighted F1:", round(f1_score(y_test, preds, average="weighted", zero_division=0), 4))
    print("\nClassification Report:\n", classification_report(y_test, preds, digits=4, zero_division=0))
    print("Confusion Matrix (rows=actual, cols=predicted):\n", confusion_matrix(y_test, preds))
    print("\nSample predicted probabilities (first 3 rows):\n", probs[:3].round(3))


if __name__ == "__main__":
    evaluate()