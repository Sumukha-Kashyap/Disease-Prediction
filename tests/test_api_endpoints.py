from io import BytesIO
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "models" in data
    assert data["models"]["heart"] is True
    assert data["models"]["pneumonia"] is True
    assert data["models"]["kidney"] is True


def test_metadata_endpoints():
    r1 = client.get("/api/metadata/heart-fields")
    assert r1.status_code == 200
    assert "fields" in r1.json()

    r2 = client.get("/api/metadata/kidney-fields")
    assert r2.status_code == 200
    assert "fields" in r2.json()


def test_heart_prediction_api():
    payload = {
        "age": 62,
        "sex": 1,
        "cp": 2,
        "trestbps": 140,
        "chol": 260,
        "fbs": 0,
        "restecg": 1,
        "thalach": 145,
        "exang": 1,
        "oldpeak": 2.0,
        "slope": 2,
        "ca": 2,
        "thal": 3,
        "patient": {
            "name": "Sumukha Kashyap",
            "age": 62,
            "gender": "Male"
        }
    }
    response = client.post("/api/predict/heart", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["disease"] == "Heart Disease"
    assert "report" in data
    assert data["report"]["patient"]["name"] == "Sumukha Kashyap"
    assert data["report"]["patient"]["age"] == "62 years"
    assert data["report"]["patient"]["gender"] == "Male"


def test_kidney_prediction_api():
    payload = {
        "Age": 55,
        "Gender": 0,
        "BMI": 27.2,
        "Smoking": 0,
        "SystolicBP": 130,
        "DiastolicBP": 85,
        "FastingBloodSugar": 95,
        "SerumCreatinine": 1.1,
        "GFR": 80.0,
        "ProteinInUrine": 0,
        "HemoglobinLevels": 13.0,
        "FamilyHistoryKidneyDisease": 0,
        "patient": {
            "name": "Sarah Connor",
            "age": 55,
            "gender": "Female"
        }
    }
    response = client.post("/api/predict/kidney", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["disease"] == "Kidney Disease"
    assert data["report"]["patient"]["name"] == "Sarah Connor"


def test_pneumonia_prediction_api():
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_xray.png", buf, "image/png")}
    data = {
        "patient_name": "Sumukha Kashyap",
        "patient_age": 25,
        "patient_gender": "Male",
    }
    response = client.post("/api/predict/pneumonia", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert res["disease"] == "Pneumonia"
    assert res["report"]["patient"]["name"] == "Sumukha Kashyap"
    assert res["report"]["patient"]["age"] == "25 years"
    assert res["report"]["patient"]["gender"] == "Male"
