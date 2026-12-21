from pathlib import Path
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

TRAIN_PATH = Path("data/processed/train.csv")
VAL_PATH = Path("data/processed/val.csv")
MODEL_DIR = Path("models")
TARGET_COL = "Diabetes_012"


def train_and_evaluate():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].astype(int)
    X_val = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL].astype(int)

    # 1. Baseline model
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    base_preds = baseline.predict(X_val)
    print("=== Baseline (Most Frequent) ===")
    print("Macro F1:", round(f1_score(y_val, base_preds, average="macro"), 4))
    print("Weighted F1:", round(f1_score(y_val, base_preds, average="weighted"), 4))

    # 2. XGBoost multiclass classifier
    xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_val)

    print("\n=== XGBoost Validation Results ===")
    print("Macro F1:", round(f1_score(y_val, xgb_preds, average="macro"), 4))
    print("Weighted F1:", round(f1_score(y_val, xgb_preds, average="weighted"), 4))
    print("\nClassification Report:\n", classification_report(y_val, xgb_preds, digits=4))
    print("Confusion Matrix (rows=actual, cols=predicted):\n", confusion_matrix(y_val, xgb_preds))

    joblib.dump(xgb, MODEL_DIR / "xgb_risk_model.joblib")
    print(f"\nSaved XGBoost model to {MODEL_DIR / 'xgb_risk_model.joblib'}")


if __name__ == "__main__":
    train_and_evaluate()