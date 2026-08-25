from __future__ import annotations

from functools import cached_property
from typing import Any, Optional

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
    {"name": "age", "label": "Age", "type": "number", "min": 1, "max": 120, "step": 1, "unit": "years"},
    {"name": "sex", "label": "Sex", "type": "select", "options": [{"value": 1, "label": "Male"}, {"value": 0, "label": "Female"}]},
    {"name": "cp", "label": "Chest pain type", "type": "select", "options": [{"value": 0, "label": "Typical angina"}, {"value": 1, "label": "Atypical angina"}, {"value": 2, "label": "Non-anginal pain"}, {"value": 3, "label": "Asymptomatic"}]},
    {"name": "trestbps", "label": "Resting blood pressure", "type": "number", "min": 70, "max": 250, "step": 1, "unit": "mm Hg"},
    {"name": "chol", "label": "Serum cholesterol", "type": "number", "min": 80, "max": 700, "step": 1, "unit": "mg/dL"},
    {"name": "fbs", "label": "Fasting blood sugar > 120 mg/dl", "type": "select", "options": [{"value": 1, "label": "True (> 120 mg/dL)"}, {"value": 0, "label": "False (<= 120 mg/dL)"}]},
    {"name": "restecg", "label": "Resting ECG", "type": "select", "options": [{"value": 0, "label": "Normal"}, {"value": 1, "label": "ST-T abnormality"}, {"value": 2, "label": "LV hypertrophy"}]},
    {"name": "thalach", "label": "Maximum heart rate", "type": "number", "min": 60, "max": 250, "step": 1, "unit": "bpm"},
    {"name": "exang", "label": "Exercise-induced angina", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}]},
    {"name": "oldpeak", "label": "ST depression", "type": "number", "min": 0, "max": 10, "step": 0.1, "unit": "mm"},
    {"name": "slope", "label": "Peak exercise ST slope", "type": "select", "options": [{"value": 0, "label": "Upsloping"}, {"value": 1, "label": "Flat"}, {"value": 2, "label": "Downsloping"}]},
    {"name": "ca", "label": "Major vessels colored", "type": "number", "min": 0, "max": 4, "step": 1, "unit": "vessels"},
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

    def predict(self, payload: HeartInput, patient_profile: Optional[dict] = None) -> dict[str, Any]:
        import pandas as pd
        from app.reports.report_builder import build_report

        values = payload.model_dump()
        patient = patient_profile or values.get("patient")

        frame = pd.DataFrame([[values[name] for name in FEATURE_ORDER]], columns=FEATURE_ORDER)
        pipeline = self.artifact["pipeline"]
        probability = float(pipeline.predict_proba(frame)[0][1])
        prediction = int(probability >= self.artifact.get("threshold", 0.5))
        label = "Elevated Heart Disease Risk" if prediction else "Lower Heart Disease Risk"
        confidence = probability if prediction else 1.0 - probability

        input_summary = {k: values.get(k) for k in FEATURE_ORDER}

        explanation = {
            "top_features": self.artifact.get("top_features", [])[:5]
        }

        report = build_report(
            "Heart Disease",
            input_summary=input_summary,
            prediction=prediction,
            probability=probability,
            patient_profile=patient,
            model_name="Heart Risk Assessment Model",
            model_version="1.0",
            explanation=explanation,
        )

        base = {
            "success": True,
            "disease": "Heart Disease",
            "label": label,
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "probability": round(probability * 100, 2),
            "risk": "High" if prediction else "Low",
            "interpretation": self._interpret(probability),
            "top_features": self.artifact.get("top_features", [])[:5],
            "report": report,
        }

        return base

    @staticmethod
    def _interpret(probability: float) -> str:
        if probability >= 0.75:
            return "Elevated model-estimated risk. Clinical evaluation and corroborating cardiovascular tests are recommended."
        if probability >= 0.5:
            return "Moderate model-estimated risk. Review of cardiovascular risk factors with a physician is advised."
        return "Lower model-estimated risk. Continue maintaining a heart-healthy lifestyle and consult a physician if symptoms arise."
