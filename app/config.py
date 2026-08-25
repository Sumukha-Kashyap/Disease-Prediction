from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
STATIC_DIR = BASE_DIR / "frontend"

HEART_MODEL_PATH = MODEL_DIR / "heart_model.joblib"
KIDNEY_MODEL_PATH = MODEL_DIR / "kidney_model.joblib"
PNEUMONIA_MODEL_PATH = MODEL_DIR / "pneumonia_model.keras"
PNEUMONIA_METADATA_PATH = MODEL_DIR / "pneumonia_metadata.json"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}
