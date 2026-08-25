import re

def extract_medical_values(text):
    data = {}

    patterns = {
        "age": r"Age\s*[:\-]?\s*(\d+)",
        "hemoglobin": r"Hemoglobin(?:\s*\(Hb\))?\s*([\d.]+)",
        "rbc": r"Total\s+RBC\s+count\s*([\d.]+)",
        "pcv": r"Packed\s+Cell\s+Volume\s*\(PCV\)\s*([\d.]+)",
        "mcv": r"Mean\s+Corpuscular\s+Volume\s*\(MCV\)\s*([\d.]+)",
        "mch": r"\bMCH\b\s*([\d.]+)",
        "mchc": r"\bMCHC\b\.?\s*([\d.]+)",
        "rdw": r"\bRDW\b\s*([\d.]+)",
        "wbc": r"Total\s+WBC\s+count\s*([\d.]+)",
        "neutrophils": r"Neutrophils\s*([\d.]+)",
        "lymphocytes": r"Lymphocytes\s*([\d.]+)",
        "eosinophils": r"Eosinophils\s*([\d.]+)",
        "monocytes": r"Monocytes\s*([\d.]+)",
        "basophils": r"Basophils\s*([\d.]+)",
        "platelets": r"Platelet\s+Count\s*([\d.]+)",
        "glucose": r"Glucose\s*[:\-]?\s*([\d.]+)",
        "creatinine": r"Creatinine\s*[:\-]?\s*([\d.]+)",
        "urea": r"Urea\s*[:\-]?\s*([\d.]+)",
        "bp": r"BP\s*[:\-]?\s*(\d+/\d+)",
        "weight": r"Weight\s*[:\-]?\s*([\d.]+)",
        "height": r"Height\s*[:\-]?\s*([\d.]+)"
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            data[key] = match.group(1)

    return data