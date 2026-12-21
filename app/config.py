from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
STATIC_DIR = BASE_DIR / "frontend"

HEART_MODEL_PATH = MODEL_DIR / "heart_model.joblib"
KIDNEY_MODEL_PATH = MODEL_DIR / "kidney_model.joblib"
HEART_ECG_MODEL_PATH = MODEL_DIR / "heart_ecg_model.keras"
HEART_ECG_METADATA_PATH = MODEL_DIR / "heart_ecg_metadata.json"
KIDNEY_CT_MODEL_PATH = MODEL_DIR / "kidney_ct_model.keras"
KIDNEY_CT_METADATA_PATH = MODEL_DIR / "kidney_ct_metadata.json"
PNEUMONIA_MODEL_PATH = MODEL_DIR / "pneumonia_model.keras"
PNEUMONIA_METADATA_PATH = MODEL_DIR / "pneumonia_metadata.json"
BRAIN_MODEL_PATH = MODEL_DIR / "brain_model.keras"
BRAIN_METADATA_PATH = MODEL_DIR / "brain_metadata.json"
LIVER_MODEL_PATH = MODEL_DIR / "liver_model.keras"
LIVER_METADATA_PATH = MODEL_DIR / "liver_metadata.json"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}


