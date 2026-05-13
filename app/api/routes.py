from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import ALLOWED_IMAGE_TYPES, MAX_UPLOAD_BYTES
from app.schemas.heart import HeartInput
from app.services.heart_service import HeartDiseaseService, HEART_FIELD_METADATA
from app.services.pneumonia_service import PneumoniaService


router = APIRouter()
heart_service = HeartDiseaseService()
pneumonia_service = PneumoniaService()


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "models": {
            "heart": heart_service.is_ready,
            "pneumonia": pneumonia_service.is_ready,
        },
    }


@router.get("/metadata/heart-fields")
def heart_fields() -> dict:
    return {"fields": HEART_FIELD_METADATA}


@router.post("/predict/heart")
def predict_heart(payload: HeartInput) -> dict:
    if not heart_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Heart disease model is not trained yet. Run scripts/train_heart.py first.",
        )
    return heart_service.predict(payload)


@router.post("/predict/pneumonia")
async def predict_pneumonia(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Upload a JPEG or PNG chest X-ray image.")

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 8 MB upload limit.")

    if not pneumonia_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Pneumonia model is not trained yet. Run scripts/train_xray.py first.",
        )

    return pneumonia_service.predict(content, file.filename or "uploaded-image")
