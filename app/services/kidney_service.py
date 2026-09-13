from __future__ import annotations

from functools import cached_property
from io import BytesIO
import json
from typing import Any, Optional

from app.config import KIDNEY_CT_METADATA_PATH, KIDNEY_CT_MODEL_PATH, KIDNEY_MODEL_PATH


# Retained for legacy tabular pipeline reference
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
    {"name": "Age", "label": "Age", "type": "number", "min": 1, "max": 120, "unit": "years"},
    {"name": "Gender", "label": "Gender", "type": "select", "options": [{"value": 1, "label": "Male"}, {"value": 0, "label": "Female"}]},
    {"name": "BMI", "label": "Body Mass Index (BMI)", "type": "number", "step": 0.1, "min": 10, "max": 80, "unit": "kg/m²"},
    {"name": "Smoking", "label": "Smoking Status", "type": "select", "options": [{"value": 1, "label": "Active / History of Smoking"}, {"value": 0, "label": "Non-smoker"}]},
    {"name": "SystolicBP", "label": "Systolic Blood Pressure", "type": "number", "min": 50, "max": 280, "unit": "mm Hg"},
    {"name": "DiastolicBP", "label": "Diastolic Blood Pressure", "type": "number", "min": 30, "max": 180, "unit": "mm Hg"},
    {"name": "FastingBloodSugar", "label": "Fasting Blood Sugar", "type": "number", "min": 40, "max": 500, "unit": "mg/dL"},
    {"name": "SerumCreatinine", "label": "Serum Creatinine", "type": "number", "step": 0.01, "min": 0.1, "max": 20.0, "unit": "mg/dL"},
    {"name": "GFR", "label": "Glomerular Filtration Rate (eGFR)", "type": "number", "step": 0.1, "min": 1, "max": 200, "unit": "mL/min/1.73m²"},
    {"name": "ProteinInUrine", "label": "Protein in Urine (Proteinuria)", "type": "select", "options": [{"value": 1, "label": "Present (Yes)"}, {"value": 0, "label": "Absent (No)"}]},
    {"name": "HemoglobinLevels", "label": "Hemoglobin Level", "type": "number", "step": 0.1, "min": 2.0, "max": 25.0, "unit": "g/dL"},
    {"name": "FamilyHistoryKidneyDisease", "label": "Family History of Kidney Disease", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}]},
]

DEFAULT_KIDNEY_CLASSES = ["Cyst", "Normal", "Stone", "Tumor"]


class KidneyDiseaseService:
    @property
    def is_ready(self) -> bool:
        return KIDNEY_CT_MODEL_PATH.exists()

    @cached_property
    def model(self) -> Any:
        import tensorflow as tf

        return tf.keras.models.load_model(KIDNEY_CT_MODEL_PATH)

    @cached_property
    def metadata(self) -> dict[str, Any]:
        if not KIDNEY_CT_METADATA_PATH.exists():
            return {}
        return json.loads(KIDNEY_CT_METADATA_PATH.read_text(encoding="utf-8"))

    @cached_property
    def class_names(self) -> list[str]:
        return self.metadata.get("class_names", DEFAULT_KIDNEY_CLASSES)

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
        filename: str = "kidney-ct.png",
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
        if lower_name == "normal":
            risk_level = "Low"
            prediction = 0
            label = "Normal Kidney CT Findings"
            interpretation = "No prominent renal parenchyma abnormalities, cysts, calculi, or neoplastic masses detected. Renal structures appear within standard morphological limits."
        elif "cyst" in lower_name:
            risk_level = "High"
            prediction = 1
            label = "Renal Cyst Pattern Identified"
            interpretation = "Renal fluid-filled cyst pattern identified in kidney parenchyma. Corroborating radiological evaluation (ultrasound / contrast CT) and nephrology follow-up recommended."
        elif "stone" in lower_name:
            risk_level = "High"
            prediction = 1
            label = "Renal Calculus / Kidney Stone Detected"
            interpretation = "Nephrolithiasis / renal calculus (kidney stone) pattern identified. Urological evaluation, symptom assessment, and metabolic workup advised."
        else:  # Tumor
            risk_level = "High"
            prediction = 1
            label = "Renal Mass / Neoplasm Pattern Detected"
            interpretation = "Solid renal mass or neoplastic tissue pattern identified. Urgent urological / oncological evaluation and contrast-enhanced diagnostic imaging required."

        input_summary = {
            "image_type": "Kidney CT Scan",
            "status": "Submitted and analyzed",
        }

        report = build_report(
            "Kidney Disease",
            input_summary=input_summary,
            prediction=prediction,
            probability=confidence,
            patient_profile=patient_profile,
            model_name="Renal Computed Tomography Deep Learning Model",
            model_version="1.0",
            risk_level_override=risk_level,
        )

        base = {
            "success": True,
            "disease": "Kidney Disease",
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