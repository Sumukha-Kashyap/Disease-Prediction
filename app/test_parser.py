from app.services.report_classifier import ReportClassifier
from app.ocr.ocr_service import extract_text
from app.services.report_parser import extract_medical_values

if __name__ == "__main__":
    try:
        text = extract_text("app/uploads/report.png")
        print("OCR TEXT:")
        print(text)
        print("\nExtracted Medical Values:")
        print(extract_medical_values(text))
        classifier = ReportClassifier()
        report_type = classifier.classify(text)
        print("\nReport Type:")
        print(report_type)
    except Exception as e:
        print(f"Parser test skipped: {e}")