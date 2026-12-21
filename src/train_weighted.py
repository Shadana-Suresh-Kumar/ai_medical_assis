from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

TRAIN_PATH = Path("data/processed/train.csv")
VAL_PATH = Path("data/processed/val.csv")
MODEL_DIR = Path("models")
TARGET_COL = "Diabetes_012"


def train_weighted():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].astype(int)
    X_val = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL].astype(int)

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    xgb_weighted = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    xgb_weighted.fit(X_train, y_train, sample_weight=sample_weights)
    preds = xgb_weighted.predict(X_val, )

    print("=== Weighted XGBoost Validation Results ===")
    print("Macro F1:", round(f1_score(y_val, preds, average="macro", zero_division=0), 4))
    print("Weighted F1:", round(f1_score(y_val, preds, average="weighted", zero_division=0), 4))
    print("\nClassification Report:\n", classification_report(y_val, preds, digits=4, zero_division=0))
    print("Confusion Matrix (rows=actual, cols=predicted):\n", confusion_matrix(y_val, preds))

    joblib.dump(xgb_weighted, MODEL_DIR / "xgb_risk_weighted.joblib")
    print(f"\nSaved weighted model to {MODEL_DIR / 'xgb_risk_weighted.joblib'}")


if __name__ == "__main__":
    train_weighted()