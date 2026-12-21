from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
XGB_MODEL_PATH = PROJECT_ROOT / "models" / "xgb_risk_weighted.joblib"

FEATURE_ORDER = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

RISK_LABELS = {
    0: "Low Risk",
    1: "Medium Risk",
    2: "High Risk",
}


def load_risk_model(model_path: Path = XGB_MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Risk model not found at {model_path}")
    return joblib.load(model_path)


def predict_risk_from_dict(model: Any, payload: dict[str, Any]) -> dict[str, Any]:
    row = {col: payload[col] for col in FEATURE_ORDER}
    X_df = pd.DataFrame([row], columns=FEATURE_ORDER)
    pred_class = int(model.predict(X_df)[0])
    probs_raw = model.predict_proba(X_df)[0].tolist()

    return {
        "risk_class": pred_class,
        "risk_label": RISK_LABELS.get(pred_class, f"Class {pred_class}"),
        "probabilities": {
            "low_risk_0": float(probs_raw[0]),
            "medium_risk_1": float(probs_raw[1]),
            "high_risk_2": float(probs_raw[2]),
        },
    }
