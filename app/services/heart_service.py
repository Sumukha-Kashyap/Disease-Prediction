from __future__ import annotations

from functools import cached_property
from io import BytesIO
import json
from typing import Any, Optional

from app.config import HEART_ECG_METADATA_PATH, HEART_ECG_MODEL_PATH, HEART_MODEL_PATH


# Retained for legacy tabular pipeline reference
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

DEFAULT_ECG_CLASSES = [
    "ECG Images of Myocardial Infarction Patients (240x12=2880)",
    "ECG Images of Patient that have History of MI (172x12=2064)",
    "ECG Images of Patient that have abnormal heartbeat (233x12=2796)",
    "Normal Person ECG Images (284x12=3408)",
]


class HeartDiseaseService:
    @property
    def is_ready(self) -> bool:
        return HEART_ECG_MODEL_PATH.exists()

    @cached_property
    def model(self) -> Any:
        import tensorflow as tf

        return tf.keras.models.load_model(HEART_ECG_MODEL_PATH)

    @cached_property
    def metadata(self) -> dict[str, Any]:
        if not HEART_ECG_METADATA_PATH.exists():
            return {}
        return json.loads(HEART_ECG_METADATA_PATH.read_text(encoding="utf-8"))

    @cached_property
    def class_names(self) -> list[str]:
        return self.metadata.get("class_names", DEFAULT_ECG_CLASSES)

    @cached_property
    def image_size(self) -> tuple[int, int]:
        if hasattr(self.model, "input_shape") and self.model.input_shape:
            _, height, width, _ = self.model.input_shape
            return int(width), int(height)
        size = self.metadata.get("image_size", 224)
        return int(size), int(size)

    def predict(
        self,
        image_bytes: bytes,
        filename: str = "heart-ecg.png",
        patient_profile: Optional[dict] = None,
    ) -> dict[str, Any]:
        import numpy as np
        from PIL import Image
        from app.reports.report_builder import build_report

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        resized = image.resize(self.image_size)
        array = np.asarray(resized, dtype="float32")
        batch = np.expand_dims(array, axis=0)

        raw = self.model.predict(batch, verbose=0)
        probabilities = raw[0].astype(float)
        top_idx = int(np.argmax(probabilities))
        predicted_class = self.class_names[top_idx] if top_idx < len(self.class_names) else f"Class {top_idx}"
        confidence = float(probabilities[top_idx])

        # Class-specific risk mapping and clinical interpretations
        lower_name = predicted_class.lower()
        if "normal" in lower_name:
            risk_level = "Low"
            prediction = 0
            label = "Normal Electrocardiogram Pattern"
            interpretation = "No prominent abnormalities or ischemic patterns detected in the submitted ECG recording. Standard cardiovascular monitoring advised."
        elif "history of mi" in lower_name:
            risk_level = "High"
            prediction = 1
            label = "Prior Myocardial Infarction Pattern Detected"
            interpretation = "Electrocardiographic markers indicative of previous myocardial infarction / ischemic myocardial damage observed. Comprehensive clinical review and cardiologist consultation advised."
        elif "myocardial infarction" in lower_name:
            risk_level = "High"
            prediction = 1
            label = "Acute Myocardial Infarction Pattern Detected"
            interpretation = "Electrocardiographic indicators consistent with acute myocardial infarction (heart attack) identified. Immediate emergency medical evaluation and cardiology consultation required."
        else:
            risk_level = "High"
            prediction = 1
            label = "Abnormal Cardiac Rhythm / Arrhythmia Detected"
            interpretation = "Patterns consistent with abnormal cardiac rhythm or conduction disturbance identified. Clinical correlation with full 12-lead ECG and rhythm monitoring recommended."

        input_summary = {
            "image_type": "ECG Image",
            "status": "Submitted and analyzed",
        }

        report = build_report(
            "Heart Disease",
            input_summary=input_summary,
            prediction=prediction,
            probability=confidence,
            patient_profile=patient_profile,
            model_name="Cardiovascular Deep Learning ECG Model",
            model_version="1.0",
            risk_level_override=risk_level,
        )

        base = {
            "success": True,
            "disease": "Heart Disease",
            "prediction": prediction,
            "label": label,
            "risk": risk_level,
            "confidence": round(confidence * 100, 2),
            "probability": round(confidence * 100, 2),
            "predicted_class": predicted_class,
            "interpretation": interpretation,
            "report": report,
        }

        return base
