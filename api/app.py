from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.medical_assistant import build_assistant

XGB_MODEL_PATH = Path("models/xgb_risk_weighted.joblib")
KB_PATH = Path("data/approved_medical_edu.md")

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


class HealthIndicatorsPayload(BaseModel):
    HighBP: int
    HighChol: int
    CholCheck: int
    BMI: float
    Smoker: int
    Stroke: int
    HeartDiseaseorAttack: int
    PhysActivity: int
    Fruits: int
    Veggies: int
    HvyAlcoholConsump: int
    AnyHealthcare: int
    NoDocbcCost: int
    GenHlth: int
    MentHlth: int
    PhysHlth: int
    DiffWalk: int
    Sex: int
    Age: int
    Education: int
    Income: int


class AssistantQuestionInput(BaseModel):
    question: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not XGB_MODEL_PATH.exists():
        raise RuntimeError(f"Risk model not found at {XGB_MODEL_PATH}")

    app.state.risk_model = joblib.load(XGB_MODEL_PATH)
    app.state.assistant = build_assistant(kb_path=KB_PATH)
    app.state.assistant_cache = {}
    yield


app = FastAPI(title="Diabetes Risk & Medical Study Assistant API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_risk(payload: HealthIndicatorsPayload):
    try:
        row = {col: getattr(payload, col) for col in FEATURE_ORDER}
        X_df = pd.DataFrame([row], columns=FEATURE_ORDER)
        pred_class = int(app.state.risk_model.predict(X_df)[0])
        probs_raw = app.state.risk_model.predict_proba(X_df)[0].tolist()

        return {
            "risk_class": pred_class,
            "risk_label": RISK_LABELS.get(pred_class, f"Class {pred_class}"),
            "probabilities": {
                "low_risk_0": float(probs_raw[0]),
                "medium_risk_1": float(probs_raw[1]),
                "high_risk_2": float(probs_raw[2]),
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/ask-assistant")
def ask_assistant(payload: AssistantQuestionInput):
    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    cache_key = q.lower()
    cached = app.state.assistant_cache.get(cache_key)
    if cached is not None:
        return {"answer": cached}
    answer = app.state.assistant.invoke(q)
    app.state.assistant_cache[cache_key] = answer
    return {"answer": answer}