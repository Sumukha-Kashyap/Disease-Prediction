from app.ocr.ocr_service import extract_text
from app.services.report_parser import extract_medical_values
from app.services.report_classifier import ReportClassifier


class AIPipeline:

    def process(self, file_path):

        # Step 1 - OCR
        text = extract_text(file_path)

        # Step 2 - Extract values
        values = extract_medical_values(text)

        # Step 3 - Detect report type
        classifier = ReportClassifier()
        report_type = classifier.classify(text)

        return {
            "report_type": report_type,
            "values": values,
            "ocr_text": text
        }