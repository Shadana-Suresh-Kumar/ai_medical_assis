from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from tensorflow import keras

TEST_PATH = Path("data/processed/test.csv")
XGB_MODEL_PATH = Path("models/xgb_risk_weighted.joblib")
KERAS_MODEL_PATH = Path("models/keras_risk_model.keras")
KERAS_SCALER_PATH = Path("models/keras_scaler.joblib")
TARGET_COL = "Diabetes_012"


def compare():
    test_df = pd.read_csv(TEST_PATH)
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].astype(int).to_numpy()

    xgb_model = joblib.load(XGB_MODEL_PATH)
    xgb_preds = xgb_model.predict(X_test)

    keras_model = keras.models.load_model(KERAS_MODEL_PATH)
    scaler = joblib.load(KERAS_SCALER_PATH)
    keras_preds = np.argmax(keras_model.predict(scaler.transform(X_test.astype(np.float32)), verbose=0), axis=1)

    rows = []
    for name, preds in [("XGBoost (Weighted)", xgb_preds), ("Keras MLP (Weighted)", keras_preds)]:
        recalls = recall_score(y_test, preds, average=None, zero_division=0)
        rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "Macro F1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
                "Weighted F1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
                "Recall Class 0": round(float(recalls[0]), 4),
                "Recall Class 1": round(float(recalls[1]), 4),
                "Recall Class 2": round(float(recalls[2]), 4),
            }
        )

    comp_df = pd.DataFrame(rows)
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    compare()