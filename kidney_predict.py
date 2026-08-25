import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/kidney_model.joblib")

print("\n===== Kidney Disease Prediction =====")

age = float(input("Age: "))
gender = int(input("Gender (0 = Female, 1 = Male): "))
bmi = float(input("BMI: "))
smoking = int(input("Smoking (0 = No, 1 = Yes): "))
systolic_bp = float(input("Systolic BP: "))
diastolic_bp = float(input("Diastolic BP: "))
fasting_blood_sugar = float(input("Fasting Blood Sugar: "))
serum_creatinine = float(input("Serum Creatinine: "))
gfr = float(input("GFR: "))
protein_in_urine = float(input("Protein In Urine (0 = No, 1 = Yes): "))
hemoglobin = float(input("Hemoglobin Levels: "))
family_history = int(input("Family History Kidney Disease (0 = No, 1 = Yes): "))

# Create DataFrame
data = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "BMI": bmi,
    "Smoking": smoking,
    "SystolicBP": systolic_bp,
    "DiastolicBP": diastolic_bp,
    "FastingBloodSugar": fasting_blood_sugar,
    "SerumCreatinine": serum_creatinine,
    "GFR": gfr,
    "ProteinInUrine": protein_in_urine,
    "HemoglobinLevels": hemoglobin,
    "FamilyHistoryKidneyDisease": family_history
}])

# Predict
prediction = model.predict(data)

# Display result
if prediction[0] == 1:
    print("\n⚠️ Prediction: Kidney Disease Detected")
else:
    print("\n✅ Prediction: Normal Kidney")