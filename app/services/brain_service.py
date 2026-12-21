from __future__ import annotations

from functools import cached_property
from io import BytesIO
import json
from typing import Any, Optional

from app.config import BRAIN_METADATA_PATH, BRAIN_MODEL_PATH

DEFAULT_BRAIN_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


class BrainDiseaseService:
    @property
    def is_ready(self) -> bool:
        return BRAIN_MODEL_PATH.exists()

    @cached_property
    def model(self) -> Any:
        import tensorflow as tf

        return tf.keras.models.load_model(BRAIN_MODEL_PATH)

    @cached_property
    def metadata(self) -> dict[str, Any]:
        if not BRAIN_METADATA_PATH.exists():
            return {}
        return json.loads(BRAIN_METADATA_PATH.read_text(encoding="utf-8"))

    @cached_property
    def class_names(self) -> list[str]:
        return self.metadata.get("class_names", DEFAULT_BRAIN_CLASSES)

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
        filename: str = "brain-mri.png",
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

        lower_name = predicted_class.lower()
        if lower_name == "notumor":
            risk_level = "Low"
            prediction = 0
            label = "No Tumor Detected (Healthy MRI Findings)"
            interpretation = (
                "No prominent brain tumor, glioma, meningioma, or pituitary lesion detected. "
                "Cerebral tissue and ventricular structures appear within standard morphological limits."
            )
        elif "glioma" in lower_name:
            risk_level = "High"
            prediction = 1
            label = "Glioma Pattern Detected"
            interpretation = (
                "Imaging features consistent with glioma (glial tissue neoplasm) identified. "
                "Immediate neurological and neurosurgical consultation recommended for detailed clinical evaluation."
            )
        elif "meningioma" in lower_name:
            risk_level = "High"
            prediction = 1
            label = "Meningioma Pattern Detected"
            interpretation = (
                "Imaging features suggestive of meningioma (meningeal tissue neoplasm) identified. "
                "Prompt neurosurgical consultation and contrast-enhanced MRI evaluation advised."
            )
        elif "pituitary" in lower_name:
            risk_level = "High"
            prediction = 1
            label = "Pituitary Tumor Pattern Detected"
            interpretation = (
                "Imaging patterns suggestive of pituitary tumor / sellar mass identified. "
                "Endocrinological and neurosurgical consultation recommended for hormonal and structural assessment."
            )
        else:
            risk_level = "High"
            prediction = 1
            label = f"Brain Abnormality Detected ({predicted_class})"
            interpretation = (
                "Potential intracranial structural abnormality identified. "
                "Detailed neurological examination and diagnostic radiological review recommended."
            )

        input_summary = {
            "image_type": "Brain MRI Scan",
            "status": "Submitted and analyzed",
        }

        report = build_report(
            "Brain Disease",
            input_summary=input_summary,
            prediction=prediction,
            probability=confidence,
            patient_profile=patient_profile,
            model_name="Brain MRI Deep Learning Classifier",
            model_version="1.0",
            risk_level_override=risk_level,
        )

        return {
            "success": True,
            "disease": "Brain Disease",
            "prediction": prediction,
            "label": label,
            "risk": risk_level,
            "confidence": round(confidence * 100, 2),
            "probability": round(confidence * 100, 2),
            "predicted_class": predicted_class,
            "interpretation": interpretation,
            "report": report,
        }
