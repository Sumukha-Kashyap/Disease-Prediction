import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

# Load dataset
df = pd.read_csv("datasets/Chronic_Kidney_Dsease_data.csv")

# Drop unnecessary columns
df = df.drop(columns=["PatientID", "DoctorInCharge"])
selected_features = [
    "Age",
    "Gender",
    "BMI",
    "Smoking",
    "SystolicBP",
    "DiastolicBP",
    "FastingBloodSugar",
    "SerumCreatinine",
    "GFR",
    "ProteinInUrine",
    "HemoglobinLevels",
    "FamilyHistoryKidneyDisease"
]
X = df[selected_features]
y = df["Diagnosis"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy * 100:.2f}%")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/kidney_model.joblib")

print("Kidney model saved successfully!")