from io import BytesIO
import numpy as np
from PIL import Image
from app.services.heart_service import HeartDiseaseService
from app.services.kidney_service import KidneyDiseaseService
from app.services.pneumonia_service import PneumoniaService
from app.services.brain_service import BrainDiseaseService
from app.services.liver_service import LiverDiseaseService


def test_heart_service_predict_cases():
    service = HeartDiseaseService()
    assert service.is_ready

    # Create dummy 128x128 image
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    patient = {"name": "Sumukha", "age": 52, "gender": "Male"}
    result = service.predict(image_bytes, filename="test_ecg.png", patient_profile=patient)

    assert result["success"] is True
    assert result["disease"] == "Heart Disease"
    assert result["risk"] in {"Low", "High"}
    assert result["prediction"] in {0, 1}
    assert "report" in result
    assert result["report"]["patient"]["name"] == "Sumukha"
    assert result["report"]["patient"]["age"] == "52 years"
    assert result["report"]["patient"]["gender"] == "Male"
    assert "probability" in result["report"]["prediction"]
    assert len(result["report"]["symptoms"]) > 0


def test_kidney_service_predict_cases():
    service = KidneyDiseaseService()
    assert service.is_ready

    # Create dummy 128x128 image
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    patient = {"name": "Sarah Connor", "age": 30, "gender": "Female"}
    result = service.predict(image_bytes, filename="test_kidney.png", patient_profile=patient)

    assert result["success"] is True
    assert result["disease"] == "Kidney Disease"
    assert result["risk"] in {"Low", "High"}
    assert result["prediction"] in {0, 1}
    assert "report" in result
    assert result["report"]["patient"]["name"] == "Sarah Connor"
    assert result["report"]["patient"]["age"] == "30 years"
    assert result["report"]["patient"]["gender"] == "Female"
    assert "probability" in result["report"]["prediction"]
    assert len(result["report"]["symptoms"]) > 0


def test_pneumonia_service_predict():
    service = PneumoniaService()
    assert service.is_ready

    # Create dummy 128x128 image
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    patient = {"name": "Test Patient", "age": 30, "gender": "Female"}
    result = service.predict(image_bytes, filename="test_xray.png", patient_profile=patient)

    assert result["success"] is True
    assert result["disease"] == "Pneumonia"
    assert "report" in result
    assert result["report"]["patient"]["name"] == "Test Patient"
    assert result["report"]["patient"]["age"] == "30 years"
    assert result["report"]["patient"]["gender"] == "Female"
    assert "probability" in result["report"]["prediction"]
    assert len(result["report"]["symptoms"]) > 0
    assert len(result["report"]["recommended_next_steps"]) > 0


def test_brain_service_predict():
    service = BrainDiseaseService()
    assert service.is_ready

    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    patient = {"name": "Alex Mercer", "age": 42, "gender": "Male"}
    result = service.predict(image_bytes, filename="test_brain.png", patient_profile=patient)

    assert result["success"] is True
    assert result["disease"] == "Brain Disease"
    assert result["risk"] in {"Low", "High"}
    assert result["prediction"] in {0, 1}
    assert "report" in result
    assert result["report"]["patient"]["name"] == "Alex Mercer"
    assert result["report"]["patient"]["age"] == "42 years"
    assert result["report"]["patient"]["gender"] == "Male"
    assert len(result["report"]["symptoms"]) > 0
    assert len(result["report"]["recommended_next_steps"]) > 0


def test_liver_service_predict():
    service = LiverDiseaseService()
    assert service.is_ready

    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    patient = {"name": "Elena Fisher", "age": 38, "gender": "Female"}
    result = service.predict(image_bytes, filename="test_liver.png", patient_profile=patient)

    assert result["success"] is True
    assert result["disease"] == "Liver Disease"
    assert result["risk"] in {"Low", "High"}
    assert result["prediction"] in {0, 1}
    assert "report" in result
    assert result["report"]["patient"]["name"] == "Elena Fisher"
    assert result["report"]["patient"]["age"] == "38 years"
    assert result["report"]["patient"]["gender"] == "Female"
    assert len(result["report"]["symptoms"]) > 0
    assert len(result["report"]["recommended_next_steps"]) > 0

