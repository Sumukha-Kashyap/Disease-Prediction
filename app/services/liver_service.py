from __future__ import annotations

from functools import cached_property
from io import BytesIO
import json
from typing import Any, Optional

from app.config import LIVER_METADATA_PATH, LIVER_MODEL_PATH

DEFAULT_LIVER_CLASSES = ["Healthy", "Hepatic_Steatosis"]


class LiverDiseaseService:
    @property
    def is_ready(self) -> bool:
        return LIVER_MODEL_PATH.exists()

    @cached_property
    def model(self) -> Any:
        import tensorflow as tf

        return tf.keras.models.load_model(LIVER_MODEL_PATH)

    @cached_property
    def metadata(self) -> dict[str, Any]:
        if not LIVER_METADATA_PATH.exists():
            return {}
        return json.loads(LIVER_METADATA_PATH.read_text(encoding="utf-8"))

    @cached_property
    def class_names(self) -> list[str]:
        # Dynamically read class_names saved by the training data loader
        return self.metadata.get("class_names", DEFAULT_LIVER_CLASSES)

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
        filename: str = "liver-ct.png",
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
        # Dynamically index into class_names loaded from metadata using argmax
        top_idx = int(np.argmax(probabilities))
        predicted_class = self.class_names[top_idx] if top_idx < len(self.class_names) else f"Class {top_idx}"
        confidence = float(probabilities[top_idx])

        lower_name = predicted_class.lower()
        is_healthy = "health" in lower_name or "normal" in lower_name

        if is_healthy:
            risk_level = "Low"
            prediction = 0
            label = "Normal Liver CT Findings"
            interpretation = (
                "Hepatic parenchyma exhibits uniform density within normal attenuation thresholds. "
                "No significant evidence of hepatic steatosis or focal parenchymal abnormalities detected."
            )
        else:
            risk_level = "High"
            prediction = 1
            label = "Hepatic Steatosis (Fatty Liver) Detected"
            interpretation = (
                "Hepatic computed tomography reveals reduced liver attenuation density consistent with "
                "hepatic steatosis (fatty liver infiltration). Hepatology consultation, metabolic workup, "
                "and dietary management recommended."
            )

        input_summary = {
            "image_type": "Liver CT Scan",
            "status": "Submitted and analyzed",
        }

        report = build_report(
            "Liver Disease",
            input_summary=input_summary,
            prediction=prediction,
            probability=confidence,
            patient_profile=patient_profile,
            model_name="Hepatic Computed Tomography Deep Learning Model",
            model_version="1.0",
            risk_level_override=risk_level,
        )

        return {
            "success": True,
            "disease": "Liver Disease",
            "prediction": prediction,
            "label": label,
            "risk": risk_level,
            "confidence": round(confidence * 100, 2),
            "probability": round(confidence * 100, 2),
            "predicted_class": predicted_class,
            "interpretation": interpretation,
            "report": report,
        }
