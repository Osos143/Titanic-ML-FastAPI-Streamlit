"""
Titanic FastAPI Service
-----------------------
This API serves predictions for the trained Titanic model:
models/titanic_random_forest_pipeline.pkl

Run from your Final Project folder:
1) pip install fastapi uvicorn joblib pandas scikit-learn pydantic
2) Train the updated notebook to create the model artifact.
3) uvicorn Titanic_API:app --reload
4) Open http://127.0.0.1:8000/docs
"""

from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Dict, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from titanic_features import RAW_FEATURES, FEATURE_ORDER, TitanicPreprocessor

# -----------------------------
# App + model configuration
# -----------------------------
MODEL_FILENAME = "titanic_random_forest_pipeline.pkl"
model = None
model_path = None


def find_model_file(filename: str = MODEL_FILENAME) -> Path:
    """Resolve the model relative to this source file, not the working directory."""
    path = Path(__file__).resolve().parent / "models" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {filename}. Run Titanic_ML_Model.ipynb first.")
    return path


def load_model() -> None:
    """Load a locally trained pipeline with the shared preprocessing step."""
    global model, model_path
    path = find_model_file()
    # joblib/pickle artifacts must come from trusted sources only.
    candidate = joblib.load(path)
    if not isinstance(getattr(candidate, "named_steps", {}).get("preprocess"), TitanicPreprocessor):
        raise ValueError("Legacy model format: retrain with the updated notebook.")
    model, model_path = candidate, path


def survival_label(value: int) -> str:
    return "Survived" if value == 1 else "Did Not Survive"


# -----------------------------
# Request schemas
# -----------------------------
class PassengerInput(BaseModel):
    # Numerical features
    Pclass: int = Field(..., ge=1, le=3, description="Passenger class: 1, 2, or 3")
    Age: float = Field(..., ge=0, le=100, description="Passenger age")
    SibSp: int = Field(..., ge=0, le=10, description="Number of siblings/spouses aboard")
    Parch: int = Field(..., ge=0, le=10, description="Number of parents/children aboard")
    Fare: float = Field(..., ge=0, description="Ticket fare")

    # User-friendly categorical fields
    Sex: Literal["male", "female"]
    Embarked: Literal["C", "Q", "S"]
    Title: Literal["Master", "Miss", "Mr", "Mrs", "Rare"]

    model_config = ConfigDict(allow_inf_nan=False, json_schema_extra={
            "example": {
                "Pclass": 3,
                "Age": 22,
                "SibSp": 1,
                "Parch": 0,
                "Fare": 7.25,
                "Sex": "male",
                "Embarked": "S",
                "Title": "Mr"
            }
        })


def build_model_dataframe(data: PassengerInput) -> pd.DataFrame:
    """Pass raw user features to the same fitted transformer used in training."""
    values = data.model_dump() if hasattr(data, "model_dump") else data.dict()
    return pd.DataFrame([values], columns=RAW_FEATURES)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_path
    try:
        load_model()
    except FileNotFoundError:
        # Keep the health endpoint available; prediction returns HTTP 503.
        model, model_path = None, None
    yield
    model, model_path = None, None


app = FastAPI(
    title="Titanic Survival Prediction API",
    description="FastAPI service for predicting Titanic passenger survival.",
    version="2.1.0", lifespan=lifespan,
)


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "message": "Titanic Survival Prediction API",
        "version": "2.1.0",
        "docs": "Visit /docs for interactive documentation"
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "model_path": model_path.name if model_path else None
    }


@app.get("/model-info")
def model_info() -> Dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    classes = [int(x) for x in getattr(model, "classes_", [0, 1])]

    return {
        "model_type": type(model.named_steps["randomforestclassifier"]).__name__,
        "model_path": model_path.name if model_path else None,
        "features": FEATURE_ORDER,
        "classes": classes,
        "class_labels": {str(c): survival_label(c) for c in classes}
    }


@app.post("/predict")
def predict(data: PassengerInput) -> Dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    X = build_model_dataframe(data)

    pred = int(model.predict(X)[0])
    label = survival_label(pred)

    response = {
        "prediction": pred,
        "prediction_label": label,
        "model_input": model.named_steps["preprocess"].transform(X).iloc[0].to_dict(),
        "received_input": data.model_dump() if hasattr(data, "model_dump") else data.dict()
    }

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = [int(x) for x in model.classes_]
        prob_map = {
            survival_label(c): round(float(p), 4)
            for c, p in zip(classes, probs)
        }
        response["probabilities"] = prob_map
        response["confidence"] = max(prob_map.values())

    return response


# Optional local run helper
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
