from __future__ import annotations

from functools import cached_property
from typing import Any, Optional
import joblib
import pandas as pd
from app.config import KIDNEY_MODEL_PATH
from app.schemas.kidney import KidneyInput

FEATURE_ORDER = [
    "Age",
    "Gender",
    "BMI",
    "Smoking",
    "SystolicBP",
    "DiastolicBP",
    "FastingBloodSugar",
    "SerumCreatinine",
    "GFR",
    "ProteinInUrine",
    "HemoglobinLevels",
    "FamilyHistoryKidneyDisease",
]

KIDNEY_FIELD_METADATA = [
    {
        "name": "Age",
        "label": "Age",
        "type": "number",
        "min": 1,
        "max": 120,
        "unit": "years",
    },
    {
        "name": "Gender",
        "label": "Gender",
        "type": "select",
        "options": [
            {"value": 1, "label": "Male"},
            {"value": 0, "label": "Female"},
        ],
    },
    {
        "name": "BMI",
        "label": "Body Mass Index (BMI)",
        "type": "number",
        "step": 0.1,
        "min": 10,
        "max": 80,
        "unit": "kg/m²",
    },
    {
        "name": "Smoking",
        "label": "Smoking Status",
        "type": "select",
        "options": [
            {"value": 1, "label": "Active / History of Smoking"},
            {"value": 0, "label": "Non-smoker"},
        ],
    },
    {
        "name": "SystolicBP",
        "label": "Systolic Blood Pressure",
        "type": "number",
        "min": 50,
        "max": 280,
        "unit": "mm Hg",
    },
    {
        "name": "DiastolicBP",
        "label": "Diastolic Blood Pressure",
        "type": "number",
        "min": 30,
        "max": 180,
        "unit": "mm Hg",
    },
    {
        "name": "FastingBloodSugar",
        "label": "Fasting Blood Sugar",
        "type": "number",
        "min": 40,
        "max": 500,
        "unit": "mg/dL",
    },
    {
        "name": "SerumCreatinine",
        "label": "Serum Creatinine",
        "type": "number",
        "step": 0.01,
        "min": 0.1,
        "max": 20.0,
        "unit": "mg/dL",
    },
    {
        "name": "GFR",
        "label": "Glomerular Filtration Rate (eGFR)",
        "type": "number",
        "step": 0.1,
        "min": 1,
        "max": 200,
        "unit": "mL/min/1.73m²",
    },
    {
        "name": "ProteinInUrine",
        "label": "Protein in Urine (Proteinuria)",
        "type": "select",
        "options": [
            {"value": 1, "label": "Present (Yes)"},
            {"value": 0, "label": "Absent (No)"},
        ],
    },
    {
        "name": "HemoglobinLevels",
        "label": "Hemoglobin Level",
        "type": "number",
        "step": 0.1,
        "min": 2.0,
        "max": 25.0,
        "unit": "g/dL",
    },
    {
        "name": "FamilyHistoryKidneyDisease",
        "label": "Family History of Kidney Disease",
        "type": "select",
        "options": [
            {"value": 1, "label": "Yes"},
            {"value": 0, "label": "No"},
        ],
    },
]


class KidneyDiseaseService:
    @property
    def is_ready(self) -> bool:
        return KIDNEY_MODEL_PATH.exists()

    @cached_property
    def model(self) -> Any:
        return joblib.load(KIDNEY_MODEL_PATH)

    def predict(self, payload: KidneyInput, patient_profile: Optional[dict] = None) -> dict[str, Any]:
        from app.reports.report_builder import build_report

        values = payload.model_dump()
        patient = patient_profile or values.get("patient")

        df = pd.DataFrame(
            [[values[name] for name in FEATURE_ORDER]],
            columns=FEATURE_ORDER,
        )

        # Get probability if available
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(df)[0]
            probability = float(probs[1]) if len(probs) > 1 else float(probs[0])
            prediction = int(probability >= 0.5)
            confidence = probability if prediction else 1.0 - probability
        else:
            prediction = int(self.model.predict(df)[0])
            probability = 0.95 if prediction == 1 else 0.05
            confidence = 0.95 if prediction == 1 else 0.98

        label = (
            "Elevated Kidney Disease Risk"
            if prediction == 1
            else "Lower Kidney Disease Risk"
        )

        input_summary = {k: values.get(k) for k in FEATURE_ORDER}

        report = build_report(
            "Kidney Disease",
            input_summary=input_summary,
            prediction=prediction,
            probability=probability,
            patient_profile=patient,
            model_name="Renal Risk Assessment Model",
            model_version="1.0",
        )

        base = {
            "success": True,
            "disease": "Kidney Disease",
            "prediction": prediction,
            "label": label,
            "risk": "High" if prediction else "Low",
            "confidence": round(confidence * 100, 2),
            "probability": round(probability * 100, 2),
            "interpretation": self._interpret(probability),
            "report": report,
        }
        return base

    @staticmethod
    def _interpret(probability: float) -> str:
        if probability >= 0.70:
            return "Elevated model-estimated risk. Comprehensive renal panel and nephrology review are recommended."
        if probability >= 0.40:
            return "Moderate model-estimated risk. Monitor blood pressure, hydration, and renal biomarkers with your doctor."
        return "Lower model-estimated risk. Renal biomarkers appear within standard ranges."