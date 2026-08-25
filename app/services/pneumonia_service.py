from __future__ import annotations

from functools import cached_property
from io import BytesIO
import json
from typing import Any, Optional

from app.config import PNEUMONIA_METADATA_PATH, PNEUMONIA_MODEL_PATH


class PneumoniaService:
    @property
    def is_ready(self) -> bool:
        return PNEUMONIA_MODEL_PATH.exists()

    @cached_property
    def model(self) -> Any:
        import tensorflow as tf

        return tf.keras.models.load_model(PNEUMONIA_MODEL_PATH)

    @cached_property
    def image_size(self) -> tuple[int, int]:
        _, height, width, _ = self.model.input_shape
        return int(width), int(height)

    @cached_property
    def metadata(self) -> dict[str, Any]:
        if not PNEUMONIA_METADATA_PATH.exists():
            return {"threshold": 0.5}
        return json.loads(PNEUMONIA_METADATA_PATH.read_text(encoding="utf-8"))

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))

    def predict(
        self,
        image_bytes: bytes,
        filename: str = "chest-xray.png",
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
        pneumonia_probability = float(raw.reshape(-1)[0])
        prediction = int(pneumonia_probability >= self.threshold)
        label = "Possible Pneumonia Detected" if prediction else "No Significant Signs of Pneumonia"
        confidence = pneumonia_probability if prediction else 1.0 - pneumonia_probability

        input_summary = {
            "image_type": "Chest X-ray Radiograph",
            "status": "Submitted and analyzed",
        }

        report = build_report(
            "Pneumonia",
            input_summary=input_summary,
            prediction=prediction,
            probability=pneumonia_probability,
            patient_profile=patient_profile,
            model_name="Pulmonary Deep Learning Screening Model",
            model_version="1.0",
        )

        base = {
            "success": True,
            "disease": "Pneumonia",
            "prediction": prediction,
            "label": label,
            "risk": "High" if prediction else "Low",
            "confidence": round(confidence * 100, 2),
            "probability": round(pneumonia_probability * 100, 2),
            "interpretation": self._interpret(pneumonia_probability, self.threshold),
            "report": report,
        }

        return base

    @staticmethod
    def _interpret(probability: float, threshold: float) -> str:
        if probability >= max(0.75, threshold + 0.1):
            return "Patterns consistent with pulmonary infiltration/pneumonia identified. Clinical evaluation and radiologist review are recommended."
        if probability >= threshold:
            return "Borderline pulmonary findings identified. Clinical correlation with patient symptoms is advised."
        return "No prominent signs of pneumonia detected by the screening model. Consult a physician if clinical symptoms persist."
