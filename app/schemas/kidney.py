# Retained for legacy tabular pipeline reference — not used by the image-based route.
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field
from app.schemas.patient import PatientProfile


class KidneyInput(BaseModel):
    Age: float = Field(..., ge=1, le=120)
    Gender: int = Field(..., ge=0, le=1)
    BMI: float = Field(..., ge=10, le=80)
    Smoking: int = Field(..., ge=0, le=1)
    SystolicBP: float = Field(..., ge=50, le=280)
    DiastolicBP: float = Field(..., ge=30, le=180)
    FastingBloodSugar: float = Field(..., ge=40, le=500)
    SerumCreatinine: float = Field(..., ge=0.1, le=20.0)
    GFR: float = Field(..., ge=1, le=200)
    ProteinInUrine: int = Field(..., ge=0, le=1)
    HemoglobinLevels: float = Field(..., ge=2.0, le=25.0)
    FamilyHistoryKidneyDisease: int = Field(..., ge=0, le=1)
    patient: Optional[PatientProfile] = None