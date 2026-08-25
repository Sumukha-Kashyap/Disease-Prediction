from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import ALLOWED_IMAGE_TYPES, MAX_UPLOAD_BYTES
from app.schemas.heart import HeartInput
from app.schemas.kidney import KidneyInput
from app.schemas.patient import PatientProfile

from app.services.heart_service import (
    HeartDiseaseService,
    HEART_FIELD_METADATA,
)

from app.services.kidney_service import (
    KidneyDiseaseService,
    KIDNEY_FIELD_METADATA,
)

from app.services.pneumonia_service import PneumoniaService


router = APIRouter()

heart_service = HeartDiseaseService()
pneumonia_service = PneumoniaService()
kidney_service = KidneyDiseaseService()


@router.get("/health")
def health():
    return {
        "status": "ok",
        "models": {
            "heart": heart_service.is_ready,
            "pneumonia": pneumonia_service.is_ready,
            "kidney": kidney_service.is_ready,
        },
    }


@router.get("/metadata/heart-fields")
def heart_fields():
    return {"fields": HEART_FIELD_METADATA}


@router.get("/metadata/kidney-fields")
def kidney_fields():
    return {"fields": KIDNEY_FIELD_METADATA}


@router.post("/predict/heart")
def predict_heart(payload: HeartInput):
    if not heart_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Heart disease model is not trained yet. Run scripts/train_heart.py first.",
        )

    patient_dict = payload.patient.model_dump() if payload.patient else None
    return heart_service.predict(payload, patient_profile=patient_dict)


@router.post("/predict/kidney")
def predict_kidney(payload: KidneyInput):
    if not kidney_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Kidney disease model is not trained yet.",
        )

    patient_dict = payload.patient.model_dump() if payload.patient else None
    return kidney_service.predict(payload, patient_profile=patient_dict)


@router.post("/predict/pneumonia")
async def predict_pneumonia(
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None),
    patient_age: Optional[int] = Form(None),
    patient_gender: Optional[str] = Form(None),
):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG or PNG chest X-ray image.",
        )

    content = await file.read()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 8 MB upload limit.",
        )

    if not pneumonia_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Pneumonia model is not trained yet. Run scripts/train_xray.py first.",
        )

    patient_profile = {}
    if patient_name:
        patient_profile["name"] = patient_name.strip()
    if patient_age is not None:
        patient_profile["age"] = patient_age
    if patient_gender:
        patient_profile["gender"] = patient_gender.strip()

    return pneumonia_service.predict(
        content,
        filename=file.filename or "chest-xray.png",
        patient_profile=patient_profile or None,
    )
