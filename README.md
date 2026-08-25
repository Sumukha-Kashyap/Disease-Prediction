# MediVision AI — Comprehensive AI Disease Screening & Decision Support System

MediVision AI is a multi-disease clinical decision-support application integrating machine learning classifiers into an end-to-end patient screening platform:

$$\text{Patient Onboarding} \longrightarrow \text{Disease Selection Hub} \longrightarrow \text{ML Inference} \longrightarrow \text{Human-Readable Report (Zero Raw JSON)} \longrightarrow \text{Print / A4 PDF}$$

---

## Features & Capabilities

- **Personalized Patient Onboarding**: Begins with demographic intake (Name, Age with validation, Biological Sex / Gender) with active session persistence.
- **Smart Demographic Auto-Population**: Automatically prefills demographic values into Heart and Kidney screening forms.
- **Multi-Disease Clinical Models**:
  - **Cardiovascular Health (Heart Disease)**: 13 multi-parametric clinical indicators evaluated via an ensemble classification pipeline (`models/heart_model.joblib`).
  - **Pulmonary Health (Pneumonia)**: Chest Radiograph (X-ray) classification using a Deep Convolutional Neural Network (`models/pneumonia_model.keras`).
  - **Renal & Kidney Health (Kidney Disease)**: 12 renal biomarkers and metabolic indicators evaluated via a Random Forest model (`models/kidney_model.joblib`).
- **Human-Readable Clinical Reports (Zero Raw JSON)**:
  - Transforms technical inputs into clean, unit-labeled parameters (`mm Hg`, `mg/dL`, `bpm`, `g/dL`, `mL/min/1.73m²`).
  - Strips all developer internals, model filenames, internal thresholds, and debug metrics.
  - High-visibility result cards, plain-language explanations, symptoms, risk factors, numbered next steps, lifestyle recommendations, and emergency warning signs.
- **A4 Printable & PDF Layout**: Clean `@media print` formatting optimized for standard A4 printing and browser "Save as PDF" without broken cards or orphaned headers.
- **Session Screening History**: Saves and views past reports generated during the session.

---

## Application Workflow Architecture

```text
                    ┌───────────────────────────┐
                    │  Patient Details Screen   │
                    │   (frontend/index.html)   │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │    Disease Selection      │
                    │ (frontend/dashboard.html) │
                    └─────────────┬─────────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                        ▼                        ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Heart Disease   │    │  Chest X-Ray     │    │  Kidney Disease  │
│ (frontend/heart) │    │(frontend/pneumo) │    │(frontend/kidney) │
└────────┬─────────┘    └────────┬─────────┘    └────────┬─────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                                 ▼
                    ┌───────────────────────────┐
                    │      FastAPI Backend      │
                    │     (app/api/routes.py)   │
                    └─────────────┬─────────────┘
                                 │
                                 ▼
                    ┌───────────────────────────┐
                    │    Report Builder         │
                    │ (app/reports/report_builder)
                    └─────────────┬─────────────┘
                                 │
                                 ▼
                    ┌───────────────────────────┐
                    │  Human-Readable Report UI │
                    │     • Zero Raw JSON       │
                    │     • Risk Stratification │
                    │     • Emergency Warning   │
                    └─────────────┬─────────────┘
                                  │
                     ┌────────────┴────────────┐
                     ▼                         ▼
             ┌───────────────┐         ┌───────────────┐
             │ Print Report  │         │ Save as PDF   │
             └───────────────┘         └───────────────┘
```

---

## Quickstart & Local Execution

### 1. Prerequisites & Virtual Environment

Ensure you have Python 3.10+ installed.

```bash
# Clone repository and enter directory
cd "c:\Users\SUMUKHA\Documents\Pneumonia (3)\Pneumonia\Pneumonia"

# Activate virtual environment (Windows)
.venv\Scripts\activate

# Install all runtime and test dependencies
pip install -r requirements.txt
```

### 2. Run the Application

Launch the FastAPI application server (serving both backend APIs and static frontend):

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Open in Browser

Open your web browser and navigate to:

👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Healthcheck and model readiness status |
| `GET` | `/api/metadata/heart-fields` | Field metadata and valid ranges for Heart screening |
| `GET` | `/api/metadata/kidney-fields` | Field metadata and valid ranges for Kidney screening |
| `POST` | `/api/predict/heart` | Multi-feature cardiovascular risk screening |
| `POST` | `/api/predict/pneumonia` | Chest X-ray image upload and pulmonary analysis |
| `POST` | `/api/predict/kidney` | Renal panel biomarker screening |

---

## Running Automated Tests

Run the full test suite using `pytest`:

```bash
python -m pytest -v
```

This verifies:
1. Health and metadata endpoints.
2. Positive and negative prediction flows for Heart, Kidney, and Pneumonia models.
3. Form validation and demographic prefill schemas.
4. Report builder output formatting and zero raw JSON integrity.

---

## Clinical Safety Notice

> **Important Notice**: This application is an artificial intelligence decision-support tool intended for preliminary health screening and educational evaluation. It does **not** constitute an official clinical diagnosis, nor does it replace the clinical judgment of a licensed healthcare provider, radiologist, cardiologist, or nephrologist. Patients with concerning symptoms or medical emergencies should seek immediate professional medical attention.
