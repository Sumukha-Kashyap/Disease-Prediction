import re

class ReportService:

    def extract_values(self, text):

        data = {}

        patterns = {
            "age": r"Age[:\s]+(\d+)",
            "gender": r"Gender[:\s]+(Male|Female)",
            "bmi": r"BMI[:\s]+([\d.]+)",
            "systolic": r"Systolic[:\s]+(\d+)",
            "diastolic": r"Diastolic[:\s]+(\d+)",
            "creatinine": r"Creatinine[:\s]+([\d.]+)",
            "gfr": r"GFR[:\s]+([\d.]+)",
            "hemoglobin": r"Hemoglobin[:\s]+([\d.]+)"
        }

        for key, pattern in patterns.items():

            match = re.search(pattern, text, re.IGNORECASE)

            if match:
                data[key] = match.group(1)

        return data