from __future__ import annotations

from functools import cached_property
from io import BytesIO
import json
from typing import Any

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

    def predict(self, image_bytes: bytes, filename: str) -> dict[str, Any]:
        import numpy as np
        from PIL import Image

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        resized = image.resize(self.image_size)
        array = np.asarray(resized, dtype="float32")
        batch = np.expand_dims(array, axis=0)

        raw = self.model.predict(batch, verbose=0)
        pneumonia_probability = float(raw.reshape(-1)[0])
        prediction = int(pneumonia_probability >= self.threshold)
        label = "Pneumonia suspected" if prediction else "Normal appearance"
        confidence = pneumonia_probability if prediction else 1.0 - pneumonia_probability

        return {
            "filename": filename,
            "label": label,
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "threshold": round(self.threshold, 4),
            "probabilities": {
                "normal": round(1.0 - pneumonia_probability, 4),
                "pneumonia": round(pneumonia_probability, 4),
            },
            "interpretation": self._interpret(pneumonia_probability, self.threshold),
        }

    @staticmethod
    def _interpret(probability: float, threshold: float) -> str:
        if probability >= max(0.8, threshold + 0.15):
            return "Strong model signal for pneumonia. Radiologist review and clinical correlation are recommended."
        if probability >= threshold:
            return "Borderline-to-moderate model signal for pneumonia. Review image quality and patient context."
        return "Model signal favors normal appearance. Do not exclude disease if clinical signs are present."
