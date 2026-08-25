import json
from app.reports.report_builder import build_report


def test_build_report_heart_with_patient():
    patient = {"name": "Sumukha Kashyap", "age": 25, "gender": "Male"}
    inputs = {
        "age": 25,
        "sex": 1,
        "cp": 1,
        "trestbps": 120,
        "chol": 190,
        "fbs": 0,
        "restecg": 0,
        "thalach": 160,
        "exang": 0,
        "oldpeak": 0.5,
        "slope": 1,
        "ca": 0,
        "thal": 1,
    }

    # Negative case
    report_neg = build_report(
        "Heart Disease",
        input_summary=inputs,
        prediction=0,
        probability=0.15,
        patient_profile=patient,
        explanation={"top_features": ["cp", "thalach"]},
    )

    assert report_neg["disease"] == "Heart Disease"
    assert report_neg["patient"]["name"] == "Sumukha Kashyap"
    assert report_neg["patient"]["age"] == "25 years"
    assert report_neg["patient"]["gender"] == "Male"
    assert report_neg["prediction"]["positive"] is False
    assert report_neg["prediction"]["risk_level"] == "Low"
    assert "No Significant Signs" in report_neg["prediction"]["status_title"]
    assert len(report_neg["assessment_summary"]) == len(inputs)
    assert any("mm Hg" in item["value"] for item in report_neg["assessment_summary"])
    assert len(report_neg["symptoms"]) > 0
    assert len(report_neg["recommended_next_steps"]) > 0
    assert len(report_neg["warning_signs"]) > 0
    assert "medical_disclaimer" in report_neg

    # Positive case
    report_pos = build_report(
        "Heart Disease",
        input_summary=inputs,
        prediction=1,
        probability=0.88,
        patient_profile=patient,
    )
    assert report_pos["prediction"]["positive"] is True
    assert report_pos["prediction"]["risk_level"] == "High"
    assert "Possible Heart Disease Detected" in report_pos["prediction"]["status_title"]


def test_build_report_pneumonia_with_patient():
    patient = {"name": "Jane Doe", "age": 45, "gender": "Female"}
    inputs = {"image_type": "Chest X-ray Radiograph"}

    report = build_report(
        "Pneumonia",
        input_summary=inputs,
        prediction=1,
        probability=0.9958,
        patient_profile=patient,
    )

    assert report["disease"] == "Pneumonia"
    assert report["patient"]["name"] == "Jane Doe"
    assert report["patient"]["age"] == "45 years"
    assert report["patient"]["gender"] == "Female"
    assert report["prediction"]["positive"] is True
    assert report["prediction"]["probability"] == 99.58
    assert report["prediction"]["risk_level"] == "High"
    assert "Possible Pneumonia Detected" in report["prediction"]["status_title"]
    assert report["recovery_or_management"]["title"] == "Recovery Guidance"
    assert len(report["warning_signs"]) > 0


def test_build_report_kidney_anonymous():
    inputs = {
        "Age": 60,
        "Gender": 0,
        "BMI": 28.5,
        "Smoking": 0,
        "SystolicBP": 140,
        "DiastolicBP": 90,
        "FastingBloodSugar": 110,
        "SerumCreatinine": 1.4,
        "GFR": 55.0,
        "ProteinInUrine": 1,
        "HemoglobinLevels": 12.0,
        "FamilyHistoryKidneyDisease": 1,
    }

    report = build_report(
        "Kidney Disease",
        input_summary=inputs,
        prediction=1,
        probability=0.78,
        patient_profile=None,
    )

    assert report["disease"] == "Kidney Disease"
    assert report["patient"]["name"] == "Anonymous Patient"
    assert report["patient"]["age"] == "60 years"
    assert report["patient"]["gender"] == "Female"
    assert report["prediction"]["positive"] is True
    assert report["prediction"]["risk_level"] == "High"
    assert any("mL/min/1.73m²" in item["value"] for item in report["assessment_summary"])


def test_zero_raw_json_in_patient_fields():
    # Audit that forbidden developer strings do not appear in human-facing fields
    patient = {"name": "Test User", "age": 35, "gender": "Prefer not to say"}
    for disease in ["Pneumonia", "Heart Disease", "Kidney Disease"]:
        report = build_report(disease, input_summary={"test_key": "test_val"}, prediction=1, probability=0.85, patient_profile=patient)
        
        # Verify forbidden strings
        forbidden = [".keras", ".joblib", "threshold:", "image_size", "model_notes"]
        report_str = json.dumps(report)
        for term in forbidden:
            assert term not in report_str, f"Forbidden developer term '{term}' found in report for {disease}"

        # Verify all human-facing sections exist and are lists of strings / structured items
        assert isinstance(report["assessment_summary"], list)
        for item in report["assessment_summary"]:
            assert "label" in item and "value" in item
            assert not item["value"].startswith("{")  # Not raw json
        assert isinstance(report["symptoms"], list)
        assert isinstance(report["recommended_next_steps"], list)
        assert isinstance(report["warning_signs"], list)
        assert isinstance(report["lifestyle_recommendations"], list)
