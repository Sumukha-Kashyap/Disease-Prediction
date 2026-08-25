from io import BytesIO
import numpy as np
from PIL import Image
from app.schemas.heart import HeartInput
from app.schemas.kidney import KidneyInput
from app.schemas.patient import PatientProfile
from app.services.heart_service import HeartDiseaseService
from app.services.kidney_service import KidneyDiseaseService
from app.services.pneumonia_service import PneumoniaService


def test_heart_service_predict_cases():
    service = HeartDiseaseService()
    assert service.is_ready

    # Case 1: Low Risk (Negative) - from validated dataset row
    payload_low = HeartInput(
        age=52,
        sex=1,
        cp=0,
        trestbps=125,
        chol=212,
        fbs=0,
        restecg=1,
        thalach=168,
        exang=0,
        oldpeak=1.0,
        slope=2,
        ca=2,
        thal=3,
        patient=PatientProfile(name="Sumukha", age=52, gender="Male"),
    )
    result_low = service.predict(payload_low)
    assert result_low["success"] is True
    assert result_low["disease"] == "Heart Disease"
    assert result_low["risk"] == "Low"
    assert result_low["prediction"] == 0
    assert result_low["report"]["prediction"]["positive"] is False

    # Case 2: High Risk (Positive) - from validated dataset row
    payload_high = HeartInput(
        age=58,
        sex=0,
        cp=0,
        trestbps=100,
        chol=248,
        fbs=0,
        restecg=0,
        thalach=122,
        exang=0,
        oldpeak=1.0,
        slope=1,
        ca=0,
        thal=2,
        patient=PatientProfile(name="High Risk Patient", age=58, gender="Female"),
    )
    result_high = service.predict(payload_high)
    assert result_high["success"] is True
    assert result_high["prediction"] == 1
    assert result_high["risk"] == "High"
    assert result_high["report"]["prediction"]["positive"] is True


def test_kidney_service_predict_cases():
    service = KidneyDiseaseService()
    assert service.is_ready

    # Case 1: Healthy Kidney
    payload_healthy = KidneyInput(
        Age=30,
        Gender=0,
        BMI=21.0,
        Smoking=0,
        SystolicBP=115,
        DiastolicBP=75,
        FastingBloodSugar=85,
        SerumCreatinine=0.8,
        GFR=110.0,
        ProteinInUrine=0,
        HemoglobinLevels=14.5,
        FamilyHistoryKidneyDisease=0,
        patient=PatientProfile(name="Healthy Patient", age=30, gender="Female"),
    )
    result_healthy = service.predict(payload_healthy)
    assert result_healthy["success"] is True
    assert result_healthy["disease"] == "Kidney Disease"
    assert result_healthy["prediction"] == 0
    assert result_healthy["report"]["prediction"]["positive"] is False

    # Case 2: Elevated Kidney Risk
    payload_risk = KidneyInput(
        Age=68,
        Gender=1,
        BMI=32.0,
        Smoking=1,
        SystolicBP=165,
        DiastolicBP=100,
        FastingBloodSugar=180,
        SerumCreatinine=3.2,
        GFR=25.0,
        ProteinInUrine=1,
        HemoglobinLevels=9.5,
        FamilyHistoryKidneyDisease=1,
        patient=PatientProfile(name="Risk Patient", age=68, gender="Male"),
    )
    result_risk = service.predict(payload_risk)
    assert result_risk["success"] is True
    assert result_risk["prediction"] == 1
    assert result_risk["report"]["prediction"]["positive"] is True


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
