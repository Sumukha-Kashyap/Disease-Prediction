class ReportClassifier:

    def classify(self, text):

        text = text.lower()

        if "hemoglobin" in text and "platelet" in text:
            return "cbc"

        elif "creatinine" in text and "gfr" in text:
            return "kidney"

        elif "cholesterol" in text or "hdl" in text or "ldl" in text:
            return "heart"

        elif "x-ray" in text or "chest" in text:
            return "pneumonia"

        return "unknown"