from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import ALLOWED_IMAGE_TYPES, MAX_UPLOAD_BYTES
from app.services.heart_service import (
    HeartDiseaseService,
    HEART_FIELD_METADATA,
)
from app.services.kidney_service import (
    KidneyDiseaseService,
    KIDNEY_FIELD_METADATA,
)
from app.services.pneumonia_service import PneumoniaService
from app.services.brain_service import BrainDiseaseService
from app.services.liver_service import LiverDiseaseService


router = APIRouter()

heart_service = HeartDiseaseService()
pneumonia_service = PneumoniaService()
kidney_service = KidneyDiseaseService()
brain_service = BrainDiseaseService()
liver_service = LiverDiseaseService()


@router.get("/health")
def health():
    return {
        "status": "ok",
        "models": {
            "heart": heart_service.is_ready,
            "pneumonia": pneumonia_service.is_ready,
            "kidney": kidney_service.is_ready,
            "brain": brain_service.is_ready,
            "liver": liver_service.is_ready,
        },
    }


@router.get("/metadata/heart-fields")
def heart_fields():
    return {
        "modality": "Cardiovascular ECG Image",
        "allowed_types": sorted(list(ALLOWED_IMAGE_TYPES)),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "fields": HEART_FIELD_METADATA,
    }


@router.get("/metadata/kidney-fields")
def kidney_fields():
    return {
        "modality": "Renal CT Scan Image",
        "allowed_types": sorted(list(ALLOWED_IMAGE_TYPES)),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "fields": KIDNEY_FIELD_METADATA,
    }


@router.get("/metadata/brain-fields")
def brain_fields():
    return {
        "modality": "Brain MRI Scan Image",
        "allowed_types": sorted(list(ALLOWED_IMAGE_TYPES)),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
    }


@router.get("/metadata/liver-fields")
def liver_fields():
    return {
        "modality": "Hepatic CT Scan Image",
        "allowed_types": sorted(list(ALLOWED_IMAGE_TYPES)),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
    }


@router.post("/predict/heart")
async def predict_heart(
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None),
    patient_age: Optional[int] = Form(None),
    patient_gender: Optional[str] = Form(None),
):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG or PNG ECG image.",
        )

    content = await file.read()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 8 MB upload limit.",
        )

    if not heart_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Heart disease ECG model is not trained yet. Run scripts/train_heart_ecg.py first.",
        )

    patient_profile = {}
    if patient_name:
        patient_profile["name"] = patient_name.strip()
    if patient_age is not None:
        patient_profile["age"] = patient_age
    if patient_gender:
        patient_profile["gender"] = patient_gender.strip()

    return heart_service.predict(
        content,
        filename=file.filename or "heart-ecg.png",
        patient_profile=patient_profile or None,
    )


@router.post("/predict/kidney")
async def predict_kidney(
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None),
    patient_age: Optional[int] = Form(None),
    patient_gender: Optional[str] = Form(None),
):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG or PNG kidney CT scan image.",
        )

    content = await file.read()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 8 MB upload limit.",
        )

    if not kidney_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Kidney disease CT model is not trained yet. Run scripts/train_kidney_ct.py first.",
        )

    patient_profile = {}
    if patient_name:
        patient_profile["name"] = patient_name.strip()
    if patient_age is not None:
        patient_profile["age"] = patient_age
    if patient_gender:
        patient_profile["gender"] = patient_gender.strip()

    return kidney_service.predict(
        content,
        filename=file.filename or "kidney-ct.png",
        patient_profile=patient_profile or None,
    )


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


@router.post("/predict/brain")
async def predict_brain(
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None),
    patient_age: Optional[int] = Form(None),
    patient_gender: Optional[str] = Form(None),
):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG or PNG brain MRI scan image.",
        )

    content = await file.read()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 8 MB upload limit.",
        )

    if not brain_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Brain disease MRI model is not trained yet. Run scripts/train_brain.py first.",
        )

    patient_profile = {}
    if patient_name:
        patient_profile["name"] = patient_name.strip()
    if patient_age is not None:
        patient_profile["age"] = patient_age
    if patient_gender:
        patient_profile["gender"] = patient_gender.strip()

    return brain_service.predict(
        content,
        filename=file.filename or "brain-mri.png",
        patient_profile=patient_profile or None,
    )


@router.post("/predict/liver")
async def predict_liver(
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None),
    patient_age: Optional[int] = Form(None),
    patient_gender: Optional[str] = Form(None),
):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG or PNG liver CT scan image.",
        )

    content = await file.read()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 8 MB upload limit.",
        )

    if not liver_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Liver disease CT model is not trained yet. Run scripts/train_liver.py first.",
        )

    patient_profile = {}
    if patient_name:
        patient_profile["name"] = patient_name.strip()
    if patient_age is not None:
        patient_profile["age"] = patient_age
    if patient_gender:
        patient_profile["gender"] = patient_gender.strip()

    return liver_service.predict(
        content,
        filename=file.filename or "liver-ct.png",
        patient_profile=patient_profile or None,
    )
