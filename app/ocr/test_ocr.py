from app.ocr.ocr_service import extract_text

if __name__ == "__main__":
    try:
        text = extract_text("app/uploads/report.png")
        print(text)
    except Exception as e:
        print(f"OCR test skipped: {e}")