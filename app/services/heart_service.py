from __future__ import annotations

from functools import cached_property
from typing import Any

from app.config import HEART_MODEL_PATH
from app.schemas.heart import HeartInput


FEATURE_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

HEART_FIELD_METADATA = [
    {"name": "age", "label": "Age", "type": "number", "min": 1, "max": 120, "step": 1},
    {"name": "sex", "label": "Sex", "type": "select", "options": [{"value": 1, "label": "Male"}, {"value": 0, "label": "Female"}]},
    {"name": "cp", "label": "Chest pain type", "type": "select", "options": [{"value": 0, "label": "Typical angina"}, {"value": 1, "label": "Atypical angina"}, {"value": 2, "label": "Non-anginal pain"}, {"value": 3, "label": "Asymptomatic"}]},
    {"name": "trestbps", "label": "Resting blood pressure", "type": "number", "min": 70, "max": 250, "step": 1},
    {"name": "chol", "label": "Serum cholesterol", "type": "number", "min": 80, "max": 700, "step": 1},
    {"name": "fbs", "label": "Fasting blood sugar > 120 mg/dl", "type": "select", "options": [{"value": 1, "label": "True"}, {"value": 0, "label": "False"}]},
    {"name": "restecg", "label": "Resting ECG", "type": "select", "options": [{"value": 0, "label": "Normal"}, {"value": 1, "label": "ST-T abnormality"}, {"value": 2, "label": "LV hypertrophy"}]},
    {"name": "thalach", "label": "Maximum heart rate", "type": "number", "min": 60, "max": 250, "step": 1},
    {"name": "exang", "label": "Exercise-induced angina", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}]},
    {"name": "oldpeak", "label": "ST depression", "type": "number", "min": 0, "max": 10, "step": 0.1},
    {"name": "slope", "label": "Peak exercise ST slope", "type": "select", "options": [{"value": 0, "label": "Upsloping"}, {"value": 1, "label": "Flat"}, {"value": 2, "label": "Downsloping"}]},
    {"name": "ca", "label": "Major vessels colored", "type": "number", "min": 0, "max": 4, "step": 1},
    {"name": "thal", "label": "Thalassemia", "type": "select", "options": [{"value": 0, "label": "Unknown"}, {"value": 1, "label": "Normal"}, {"value": 2, "label": "Fixed defect"}, {"value": 3, "label": "Reversible defect"}]},
]


class HeartDiseaseService:
    @property
    def is_ready(self) -> bool:
        return HEART_MODEL_PATH.exists()

    @cached_property
    def artifact(self) -> dict[str, Any]:
        import joblib

        return joblib.load(HEART_MODEL_PATH)

    def predict(self, payload: HeartInput) -> dict[str, Any]:
        import pandas as pd

        values = payload.model_dump()
        frame = pd.DataFrame([[values[name] for name in FEATURE_ORDER]], columns=FEATURE_ORDER)
        pipeline = self.artifact["pipeline"]
        probability = float(pipeline.predict_proba(frame)[0][1])
        prediction = int(probability >= self.artifact.get("threshold", 0.5))
        label = "Elevated heart disease risk" if prediction else "Lower heart disease risk"
        confidence = probability if prediction else 1.0 - probability

        return {
            "label": label,
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "probability": round(probability, 4),
            "threshold": self.artifact.get("threshold", 0.5),
            "top_features": self.artifact.get("top_features", [])[:5],
            "interpretation": self._interpret(probability),
        }

    @staticmethod
    def _interpret(probability: float) -> str:
        if probability >= 0.75:
            return "High model-estimated risk. Prioritize clinical review and corroborating diagnostics."
        if probability >= 0.5:
            return "Moderate model-estimated risk. Review risk factors and consider follow-up testing."
        return "Lower model-estimated risk. Continue clinical assessment if symptoms or history warrant concern."
