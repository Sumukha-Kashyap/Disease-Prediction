from fastapi import APIRouter, UploadFile, File
from app.ocr.ocr_service import save_uploaded_file

router = APIRouter()

@router.post("/upload-report")
async def upload_report(file: UploadFile = File(...)):
    file_path = save_uploaded_file(file)

    return {
        "message": "Report uploaded successfully",
        "file_path": file_path
    }
