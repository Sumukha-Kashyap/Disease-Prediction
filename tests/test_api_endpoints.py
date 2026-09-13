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
    assert data["models"]["brain"] is True
    assert data["models"]["liver"] is True


def test_metadata_endpoints():
    r1 = client.get("/api/metadata/heart-fields")
    assert r1.status_code == 200
    assert "fields" in r1.json()

    r2 = client.get("/api/metadata/kidney-fields")
    assert r2.status_code == 200
    assert "fields" in r2.json()

    r3 = client.get("/api/metadata/brain-fields")
    assert r3.status_code == 200
    assert r3.json()["modality"] == "Brain MRI Scan Image"

    r4 = client.get("/api/metadata/liver-fields")
    assert r4.status_code == 200
    assert r4.json()["modality"] == "Hepatic CT Scan Image"


def test_heart_prediction_api():
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_ecg.png", buf, "image/png")}
    data = {
        "patient_name": "Sumukha Kashyap",
        "patient_age": 62,
        "patient_gender": "Male",
    }
    response = client.post("/api/predict/heart", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert res["disease"] == "Heart Disease"
    assert "report" in res
    assert res["report"]["patient"]["name"] == "Sumukha Kashyap"
    assert res["report"]["patient"]["age"] == "62 years"
    assert res["report"]["patient"]["gender"] == "Male"


def test_kidney_prediction_api():
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_kidney.png", buf, "image/png")}
    data = {
        "patient_name": "Sarah Connor",
        "patient_age": 55,
        "patient_gender": "Female",
    }
    response = client.post("/api/predict/kidney", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert res["disease"] == "Kidney Disease"
    assert "report" in res
    assert res["report"]["patient"]["name"] == "Sarah Connor"
    assert res["report"]["patient"]["age"] == "55 years"
    assert res["report"]["patient"]["gender"] == "Female"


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


def test_brain_prediction_api():
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_brain.png", buf, "image/png")}
    data = {
        "patient_name": "Alex Mercer",
        "patient_age": 42,
        "patient_gender": "Male",
    }
    response = client.post("/api/predict/brain", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert res["disease"] == "Brain Disease"
    assert "report" in res
    assert res["report"]["patient"]["name"] == "Alex Mercer"
    assert res["report"]["patient"]["age"] == "42 years"
    assert res["report"]["patient"]["gender"] == "Male"
    assert res["predicted_class"] in ["glioma", "meningioma", "notumor", "pituitary"]


def test_liver_prediction_api():
    img = Image.fromarray((np.random.rand(128, 128, 3) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_liver.png", buf, "image/png")}
    data = {
        "patient_name": "Elena Fisher",
        "patient_age": 38,
        "patient_gender": "Female",
    }
    response = client.post("/api/predict/liver", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert res["disease"] == "Liver Disease"
    assert "report" in res
    assert res["report"]["patient"]["name"] == "Elena Fisher"
    assert res["report"]["patient"]["age"] == "38 years"
    assert res["report"]["patient"]["gender"] == "Female"
    assert res["predicted_class"] in ["Healthy", "Hepatic_Steatosis"]
