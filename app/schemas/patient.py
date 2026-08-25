from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class PatientProfile(BaseModel):
    name: Optional[str] = Field(None, max_length=100, description="Patient full name")
    age: Optional[int] = Field(None, ge=1, le=120, description="Patient age in years")
    gender: Optional[str] = Field(None, description="Patient gender (e.g. Male, Female, Other, Prefer not to say)")
