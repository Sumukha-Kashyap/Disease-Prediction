from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "diseases.json"


def _load_disease_info() -> Dict[str, Any]:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


DISEASE_INFO = _load_disease_info()


def _format_heart_inputs(raw: dict) -> List[Dict[str, str]]:
    if raw.get("image_type"):
        return [
            {"label": "Assessment Type", "value": "Cardiovascular Electrocardiogram (ECG) AI Screening"},
            {"label": "Image Submission", "value": "ECG rhythm strip image uploaded and analyzed"},
            {"label": "Analysis Target", "value": "Cardiac rhythm, morphology & myocardial infarction patterns"},
            {"label": "Quality Status", "value": "Processed successfully for AI feature screening"}
        ]

    labels = {
        "age": ("Age", lambda v: f"{v} years"),
        "sex": ("Sex", lambda v: "Male" if int(v) == 1 else "Female"),
        "cp": ("Chest Pain Type", lambda v: {
            0: "Typical angina",
            1: "Atypical angina",
            2: "Non-anginal chest pain",
            3: "Asymptomatic"
        }.get(int(v), str(v))),
        "trestbps": ("Resting Blood Pressure", lambda v: f"{v} mm Hg"),
        "chol": ("Serum Cholesterol", lambda v: f"{v} mg/dL"),
        "fbs": ("Fasting Blood Sugar", lambda v: "> 120 mg/dL (Elevated)" if int(v) == 1 else "<= 120 mg/dL (Normal)"),
        "restecg": ("Resting Electrocardiogram (ECG)", lambda v: {
            0: "Normal",
            1: "ST-T wave abnormality",
            2: "Probable / definite left ventricular hypertrophy"
        }.get(int(v), str(v))),
        "thalach": ("Maximum Heart Rate Achieved", lambda v: f"{v} bpm"),
        "exang": ("Exercise-Induced Angina", lambda v: "Yes" if int(v) == 1 else "No"),
        "oldpeak": ("ST Depression Induced by Exercise", lambda v: f"{v} mm"),
        "slope": ("Peak Exercise ST Segment Slope", lambda v: {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping"
        }.get(int(v), str(v))),
        "ca": ("Major Vessels Colored by Fluoroscopy", lambda v: f"{v} vessel(s)"),
        "thal": ("Thalassemia Status", lambda v: {
            0: "Unknown / Not recorded",
            1: "Normal blood flow",
            2: "Fixed perfusion defect",
            3: "Reversible perfusion defect"
        }.get(int(v), str(v))),
    }

    formatted = []
    for k, (name, formatter) in labels.items():
        if k in raw and raw[k] is not None:
            try:
                val_str = formatter(raw[k])
            except Exception:
                val_str = str(raw[k])
            formatted.append({"label": name, "value": val_str})
    return formatted


def _format_kidney_inputs(raw: dict) -> List[Dict[str, str]]:
    if raw.get("image_type"):
        return [
            {"label": "Assessment Type", "value": "Renal Computed Tomography (CT) AI Screening"},
            {"label": "Image Submission", "value": "Kidney CT scan image uploaded and analyzed"},
            {"label": "Analysis Target", "value": "Renal parenchyma, cysts, calculi & neoplastic lesions"},
            {"label": "Quality Status", "value": "Processed successfully for AI feature screening"}
        ]

    labels = {
        "Age": ("Age", lambda v: f"{int(v)} years"),
        "Gender": ("Gender", lambda v: "Male" if int(v) == 1 else "Female"),
        "BMI": ("Body Mass Index (BMI)", lambda v: f"{float(v):.1f} kg/m²"),
        "Smoking": ("Smoking Status", lambda v: "Active / History of smoking" if int(v) == 1 else "Non-smoker"),
        "SystolicBP": ("Systolic Blood Pressure", lambda v: f"{int(v)} mm Hg"),
        "DiastolicBP": ("Diastolic Blood Pressure", lambda v: f"{int(v)} mm Hg"),
        "FastingBloodSugar": ("Fasting Blood Sugar", lambda v: f"{float(v):.1f} mg/dL"),
        "SerumCreatinine": ("Serum Creatinine", lambda v: f"{float(v):.2f} mg/dL"),
        "GFR": ("Glomerular Filtration Rate (eGFR)", lambda v: f"{float(v):.1f} mL/min/1.73m²"),
        "ProteinInUrine": ("Protein Detected in Urine", lambda v: "Present (Proteinuria)" if int(v) == 1 else "Absent (Normal)"),
        "HemoglobinLevels": ("Hemoglobin Level", lambda v: f"{float(v):.1f} g/dL"),
        "FamilyHistoryKidneyDisease": ("Family History of Kidney Disease", lambda v: "Yes" if int(v) == 1 else "No"),
    }

    formatted = []
    for k, (name, formatter) in labels.items():
        if k in raw and raw[k] is not None:
            try:
                val_str = formatter(raw[k])
            except Exception:
                val_str = str(raw[k])
            formatted.append({"label": name, "value": val_str})
    return formatted


def _format_xray_inputs(raw: dict) -> List[Dict[str, str]]:
    return [
        {"label": "Assessment Type", "value": "Chest Radiograph (X-ray) AI Screening"},
        {"label": "Image Submission", "value": "Chest X-ray image uploaded and analyzed"},
        {"label": "Analysis Target", "value": "Lung parenchyma & pulmonary infiltration patterns"},
        {"label": "Quality Status", "value": "Processed successfully for AI feature screening"}
    ]


def _format_brain_inputs(raw: dict) -> List[Dict[str, str]]:
    return [
        {"label": "Assessment Type", "value": "Brain Magnetic Resonance Imaging (MRI) AI Screening"},
        {"label": "Image Submission", "value": "Brain MRI scan image uploaded and analyzed"},
        {"label": "Analysis Target", "value": "Cerebral tissue, ventricular symmetry & lesion classification"},
        {"label": "Quality Status", "value": "Processed successfully for AI feature screening"}
    ]


def _format_liver_inputs(raw: dict) -> List[Dict[str, str]]:
    return [
        {"label": "Assessment Type", "value": "Hepatic Computed Tomography (CT) AI Screening"},
        {"label": "Image Submission", "value": "Abdominal/Liver CT scan image uploaded and analyzed"},
        {"label": "Analysis Target", "value": "Hepatic parenchyma, attenuation density & steatosis patterns"},
        {"label": "Quality Status", "value": "Processed successfully for AI feature screening"}
    ]


def _risk_level_from_probability(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Moderate"
    return "Low"


def build_report(
    disease_key: str,
    input_summary: dict,
    prediction: int,
    probability: Optional[float],
    patient_profile: Optional[dict] = None,
    model_name: Optional[str] = None,
    model_version: Optional[str] = None,
    explanation: Optional[dict] = None,
    risk_level_override: Optional[str] = None,
) -> dict:
    disease_meta = DISEASE_INFO.get(disease_key, {})
    now = datetime.now(timezone.utc)
    screening_date = now.strftime("%d %B %Y")
    screening_time = now.strftime("%I:%M %p UTC")

    # Patient profile normalization
    patient_info = {
        "name": (patient_profile.get("name") or "").strip() if patient_profile else "",
        "age": patient_profile.get("age") if patient_profile else None,
        "gender": (patient_profile.get("gender") or "").strip() if patient_profile else "",
    }

    # If demographic fields were provided in input_summary (e.g. Heart/Kidney), use them as fallback
    if not patient_info["age"]:
        if "age" in input_summary and input_summary["age"]:
            patient_info["age"] = int(input_summary["age"])
        elif "Age" in input_summary and input_summary["Age"]:
            patient_info["age"] = int(input_summary["Age"])

    if not patient_info["gender"]:
        if "sex" in input_summary and input_summary["sex"] is not None:
            patient_info["gender"] = "Male" if int(input_summary["sex"]) == 1 else "Female"
        elif "Gender" in input_summary and input_summary["Gender"] is not None:
            patient_info["gender"] = "Male" if int(input_summary["Gender"]) == 1 else "Female"

    # Human readable patient display
    display_patient = {
        "name": patient_info["name"] if patient_info["name"] else "Anonymous Patient",
        "age": f"{patient_info['age']} years" if patient_info["age"] is not None else "Not specified",
        "gender": patient_info["gender"] if patient_info["gender"] else "Not specified",
        "screening_date": screening_date,
        "screening_time": screening_time,
    }

    prob_pct = None
    risk_level = "Low"
    if risk_level_override is not None:
        # Multi-class image services (Heart ECG, Kidney CT) supply a class-based
        # risk bucket directly; probability is still displayed as model confidence.
        risk_level = risk_level_override
        if probability is not None:
            prob_pct = round(float(probability) * 100, 2)
    elif probability is not None:
        prob_pct = round(float(probability) * 100, 2)
        risk_level = _risk_level_from_probability(float(probability))
    elif bool(prediction):
        risk_level = "High"

    is_positive = bool(prediction)

    # Screening type
    screening_types = {
        "Pneumonia": "Chest Radiograph (X-ray) Pulmonary Screening",
        "Heart Disease": "Cardiovascular Electrocardiogram (ECG) AI Screening" if input_summary.get("image_type") else "Cardiovascular Risk Factor & Clinical Indicator Screening",
        "Kidney Disease": "Renal Computed Tomography (CT) AI Screening" if input_summary.get("image_type") else "Renal Function & Biomarker Risk Screening",
        "Brain Disease": "Brain Magnetic Resonance Imaging (MRI) AI Screening",
        "Liver Disease": "Hepatic Computed Tomography (CT) AI Screening",
    }
    screening_type = screening_types.get(disease_key, f"{disease_key} AI Screening")

    # Status title and plain-language summary
    if is_positive:
        status_title = f"Possible {disease_key} Detected"
        plain_summary = (
            f"The AI screening system identified patterns in the submitted data that are associated with {disease_key}. "
            f"This indicates an elevated risk indicator and warrants prompt medical consultation."
        )
    else:
        status_title = f"No Significant Signs of {disease_key} Detected"
        plain_summary = (
            f"The AI model did not identify patterns strongly associated with {disease_key} in the submitted information. "
            f"Please note that an AI screening cannot replace a medical evaluation; consult a healthcare provider if you have any ongoing symptoms."
        )

    # Human-readable input items (ZERO RAW JSON)
    if disease_key == "Heart Disease":
        human_inputs = _format_heart_inputs(input_summary)
    elif disease_key == "Kidney Disease":
        human_inputs = _format_kidney_inputs(input_summary)
    elif disease_key == "Pneumonia":
        human_inputs = _format_xray_inputs(input_summary)
    elif disease_key == "Brain Disease":
        human_inputs = _format_brain_inputs(input_summary)
    elif disease_key == "Liver Disease":
        human_inputs = _format_liver_inputs(input_summary)
    else:
        human_inputs = [{"label": k.replace("_", " ").title(), "value": str(v)} for k, v in input_summary.items()]

    # Clean explanation factors without internal filenames or debug thresholds
    plain_factors: List[str] = []
    if explanation and "top_features" in explanation and isinstance(explanation["top_features"], list):
        feat_map = {
            "cp": "Chest pain characteristics",
            "thalach": "Peak heart rate during exertion",
            "oldpeak": "ST segment depression response",
            "ca": "Number of major blood vessels colored",
            "thal": "Myocardial blood perfusion findings",
            "chol": "Serum cholesterol level",
            "trestbps": "Resting blood pressure measurement",
            "age": "Age demographic risk baseline",
            "exang": "Presence of exercise-induced angina",
            "slope": "ST slope response during stress",
            "fbs": "Fasting blood sugar status",
            "restecg": "Baseline resting ECG readings"
        }
        for f in explanation["top_features"]:
            f_key = f.get("feature", "") if isinstance(f, dict) else str(f)
            if f_key:
                name = feat_map.get(f_key, f_key.replace("_", " ").title())
                plain_factors.append(name)

    recovery_or_mgmt = disease_meta.get("recovery_or_management", {
        "title": "Health & Recovery Guidance",
        "points": disease_meta.get("treatment_and_management", [])
    })

    report = {
        "report_id": f"{disease_key.upper().replace(' ', '-')}-{now.strftime('%Y%m%d%H%M%S')}",
        "generated_at": now.isoformat(),
        "application": "MediVision AI Healthcare Screening",
        "disease": disease_key,
        "screening_type": screening_type,
        "patient": display_patient,
        "prediction": {
            "positive": is_positive,
            "status_title": status_title,
            "probability": prob_pct,
            "probability_label": f"{prob_pct}%" if prob_pct is not None else "Analyzed by AI Classifier",
            "risk_level": risk_level,
            "plain_summary": plain_summary,
            "notice": "This is an AI-based screening result and does not constitute a confirmed medical diagnosis.",
        },
        "assessment_summary": human_inputs,
        "factors_considered": plain_factors,
        "disease_information": {
            "name": disease_meta.get("name", disease_key),
            "plain_title": disease_meta.get("plain_title", f"About {disease_key}"),
            "description": disease_meta.get("description", ""),
            "specialty": disease_meta.get("specialty", "General Medicine"),
        },
        "symptoms": disease_meta.get("symptoms", []),
        "risk_factors": disease_meta.get("risk_factors", []),
        "recommended_next_steps": disease_meta.get("recommended_next_steps", []),
        "treatment_and_management": disease_meta.get("treatment_and_management", []),
        "recovery_or_management": recovery_or_mgmt,
        "lifestyle_recommendations": disease_meta.get("lifestyle_recommendations", []),
        "warning_signs": disease_meta.get("warning_signs", []),
        "follow_up": disease_meta.get("follow_up", []),
        "medical_disclaimer": disease_meta.get(
            "medical_disclaimer",
            (
                "This report is generated using an artificial intelligence screening system. "
                "It is intended to provide preliminary educational information and does not constitute a medical diagnosis. "
                "A positive result does not confirm that you have the condition, and a negative result does not completely rule it out. "
                "Please consult a qualified healthcare professional for diagnosis, treatment, and personalized medical advice."
            )
        ),
    }

    return report
