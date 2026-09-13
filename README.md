# MediVision AI — Comprehensive Multi-Modal Clinical AI Screening System

MediVision AI is a unified, multi-disease clinical decision-support platform integrating deep learning computer vision classifiers into an end-to-end medical screening application:

$$\text{Patient Profile} \longrightarrow \text{Modality Hub} \longrightarrow \text{Deep Learning Image Inference} \longrightarrow \text{Clinical Report (Zero Raw JSON)} \longrightarrow \text{Print / A4 PDF}$$

---

## Modalities & Architecture

All five disease screening modules follow a consistent, unified image-based computer vision architecture:

1. **Cardiovascular Health (Heart Disease)**:
   - **Modality**: 12-lead Electrocardiogram (ECG) rhythm strip / trace image.
   - **Architecture**: Deep Transfer Learning classifier (`EfficientNetB0` / Softmax 4-class).
   - **Classes**:
     1. Normal Person ECG Images (`Low Risk`)
     2. ECG Images of Patient that have abnormal heartbeat (`High Risk - Arrhythmia`)
     3. ECG Images of Myocardial Infarction Patients (`High Risk - Acute MI`)
     4. ECG Images of Patient that have History of MI (`High Risk - Prior MI`)
   - **Artifacts**: `models/heart_ecg_model.keras`, `models/heart_ecg_metadata.json`, `reports/heart_ecg_metrics.json`.

2. **Pulmonary Health (Pneumonia)**:
   - **Modality**: Posterior-Anterior (PA) / Anterior-Posterior (AP) Chest Radiograph (X-ray).
   - **Architecture**: Deep Convolutional Neural Network with specificity calibration.
   - **Classes**: `NORMAL`, `PNEUMONIA`.
   - **Artifacts**: `models/pneumonia_model.keras`, `models/pneumonia_metadata.json`, `reports/pneumonia_metrics.json`.

3. **Renal & Kidney Health (Kidney Disease)**:
   - **Modality**: Abdominal / Renal Computed Tomography (CT) scan cross-sectional image.
   - **Architecture**: Deep Transfer Learning classifier (`EfficientNetB0` / Softmax 4-class).
   - **Classes**:
     1. Normal (`Low Risk`)
     2. Cyst (`High Risk - Renal Cyst`)
     3. Stone (`High Risk - Nephrolithiasis`)
     4. Tumor (`High Risk - Renal Mass / Neoplasm`)
   - **Artifacts**: `models/kidney_ct_model.keras`, `models/kidney_ct_metadata.json`, `reports/kidney_ct_metrics.json`.

4. **Neurological & Brain Health (Brain Disease)**:
   - **Modality**: Brain Magnetic Resonance Imaging (MRI) axial / coronal scan slice.
   - **Architecture**: Deep Transfer Learning classifier (`EfficientNetB0` / Softmax 4-class).
   - **Classes**:
     1. `notumor` (`Low Risk - Healthy Brain MRI`)
     2. `glioma` (`High Risk - Glial Neoplasm`)
     3. `meningioma` (`High Risk - Meningeal Neoplasm`)
     4. `pituitary` (`High Risk - Sellar / Pituitary Mass`)
   - **Artifacts**: `models/brain_model.keras`, `models/brain_metadata.json`, `reports/brain_metrics.json`.

5. **Hepatic & Liver Health (Liver Disease)**:
   - **Modality**: Abdominal / Liver Computed Tomography (CT) scan cross-sectional image.
   - **Architecture**: Deep Transfer Learning classifier (`EfficientNetB0` / Softmax binary classifier).
   - **Classes**:
     1. `Healthy` (`Low Risk - Normal Hepatic Attenuation`)
     2. `Hepatic_Steatosis` (`High Risk - Fatty Liver Infiltration`)
   - **Artifacts**: `models/liver_model.keras`, `models/liver_metadata.json`, `reports/liver_metrics.json`.

6. **Legacy Tabular Pipeline (Retained Reference)**:
   - The initial tabular ML models (`models/heart_model.joblib`, `models/kidney_model.joblib`, `heart.csv`, `kidney_predict.py`, `scripts/train_heart.py`, `scripts/train_kidney.py`) are fully preserved in the repository for academic comparison, viva presentation, and comparative benchmarking against the image models.

---

## Application Workflow Architecture

```text
                                  ┌───────────────────────────┐
                                  │  Patient Details Intake   │
                                  │   (frontend/index.html)   │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                  ┌───────────────────────────┐
                                  │    Disease Selection      │
                                  │ (frontend/dashboard.html) │
                                  └─────────────┬─────────────┘
                                                │
         ┌──────────────────┬───────────────────┼───────────────────┬──────────────────┐
         ▼                  ▼                   ▼                   ▼                  ▼
┌──────────────────┐┌──────────────────┐┌──────────────────┐┌──────────────────┐┌──────────────────┐
│  ECG Upload      ││  Chest X-Ray     ││  Kidney CT Scan  ││  Brain MRI Scan  ││  Liver CT Scan   │
│ (frontend/heart) ││(frontend/pneumo) ││(frontend/kidney) ││ (frontend/brain) ││ (frontend/liver) │
└────────┬─────────┘└────────┬─────────┘└────────┬─────────┘└────────┬─────────┘└────────┬─────────┘
         │                  │                   │                   │                  │
         └──────────────────┴───────────────────┼───────────────────┴──────────────────┘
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
                                  │     • Clinical Risk Level │
                                  │     • Emergency Warnings  │
                                  └─────────────┬─────────────┘
                                                │
                                   ┌────────────┴────────────┐
                                   ▼                         ▼
                           ┌───────────────┐         ┌───────────────┐
                           │ Print Report  │         │ Save as PDF   │
                           └───────────────┘         └───────────────┘
```

---

## Project Structure

```text
Pneumonia/
├── app/
│   ├── api/
│   │   └── routes.py             # Healthcheck, metadata, and prediction endpoints (5 modules)
│   ├── data/
│   │   └── diseases.json         # Clinical knowledge base & reference guidance
│   ├── reports/
│   │   └── report_builder.py     # Patient-facing human-readable clinical report builder
│   ├── services/
│   │   ├── pneumonia_service.py  # Chest X-ray CNN inference service
│   │   ├── heart_service.py      # 12-lead ECG 4-class classifier service
│   │   ├── kidney_service.py     # Renal CT 4-class lesion classifier service
│   │   ├── brain_service.py      # Brain MRI 4-class tumor classifier service
│   │   └── liver_service.py      # Hepatic CT steatosis classifier service (dynamic class indexing)
│   ├── config.py                 # Paths, upload boundaries, and model file definitions
│   └── main.py                   # FastAPI initialization & static file mounting
├── datasets/
│   ├── ecg_images/               # Prepared train / val / test splits for ECG
│   ├── kidney_ct_images/         # Prepared train / val / test splits for Kidney CT
│   ├── brain_images/             # Prepared train / val / test splits for Brain MRI
│   └── liver_images/             # Prepared train / val / test splits for Liver CT
├── frontend/
│   ├── index.html                # Patient intake & onboarding
│   ├── dashboard.html            # Multi-disease selection hub
│   ├── pneumonia.html            # Chest X-ray pulmonary screening interface
│   ├── heart.html                # ECG cardiovascular screening interface
│   ├── kidney.html               # Renal CT screening interface
│   ├── brain.html                # Brain MRI tumor screening interface
│   ├── liver.html                # Hepatic CT screening interface
│   ├── app.js                    # Client application logic & dynamic report rendering
│   └── styles.css                # Clinical design system styling
├── models/
│   ├── pneumonia_model.keras     # Trained Chest X-ray model
│   ├── heart_ecg_model.keras     # Trained Heart ECG model
│   ├── kidney_ct_model.keras     # Trained Kidney CT model
│   ├── brain_model.keras         # Trained Brain MRI model
│   └── liver_model.keras         # Trained Liver CT model
├── reports/                      # Evaluation metrics (precision, recall, F1, confusion matrices)
├── scripts/
│   ├── prepare_ecg_dataset.py       # ECG split builder
│   ├── prepare_kidney_ct_dataset.py # Kidney CT split builder
│   ├── prepare_brain_dataset.py     # Brain MRI split builder
│   ├── prepare_liver_dataset.py     # Liver CT split builder
│   ├── train_xray.py                # X-ray training pipeline
│   ├── train_heart_ecg.py           # ECG training pipeline
│   ├── train_kidney_ct.py           # Kidney CT training pipeline
│   ├── train_brain.py               # Brain MRI training pipeline
│   └── train_liver.py               # Liver CT training pipeline (records class names to metadata)
├── tests/
│   ├── test_api_endpoints.py     # Endpoint and prediction integration tests
│   ├── test_diseases_metadata.py # Clinical metadata schema validation
│   ├── test_report_builder.py    # Zero raw JSON & report integrity tests
│   └── test_services.py          # Service-layer direct prediction tests
└── requirements.txt              # Project dependencies
```

---

## Dataset Preparation & Model Training

### 1. Dataset Preparation Scripts

The original raw datasets (`ECG/`, `Kidney dataset/`, `Brain dataset/`, and `Liver dataset/`) are left completely untouched. Dedicated scripts organize reproducible splits into `datasets/`:

```bash
# Carves 15% validation split from ECG/train into datasets/ecg_images/
python scripts/prepare_ecg_dataset.py

# Performs 70% train / 15% val / 15% test split for Kidney CT into datasets/kidney_ct_images/
python scripts/prepare_kidney_ct_dataset.py

# Carves 15% validation split from Brain dataset/Training into datasets/brain_images/
python scripts/prepare_brain_dataset.py

# Performs 70% train / 15% val / 15% test split for Liver CT into datasets/liver_images/
python scripts/prepare_liver_dataset.py
```

### 2. Model Training Scripts

All training scripts mirror the `scripts/train_xray.py` pattern with transfer learning, data augmentation, balanced class weighting, and metric logging:

```bash
# Train Heart ECG 4-class classifier
python scripts/train_heart_ecg.py --epochs 10 --batch-size 32

# Train Kidney CT 4-class classifier
python scripts/train_kidney_ct.py --epochs 10 --batch-size 64

# Train Pneumonia X-ray classifier
python scripts/train_xray.py --epochs 10 --batch-size 32

# Train Brain MRI 4-class tumor classifier
python scripts/train_brain.py --epochs 3 --batch-size 32

# Train Liver CT 2-class steatosis classifier
python scripts/train_liver.py --epochs 3 --batch-size 32
```

---

## Quickstart & Local Execution

### 1. Prerequisites & Virtual Environment

Ensure you have Python 3.10+ installed.

```bash
# Activate virtual environment
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Application

Launch the FastAPI application server:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Open in Browser

Navigate to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## API Reference

| Method | Endpoint | Payload | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | None | Service & model readiness status (`heart`, `pneumonia`, `kidney`, `brain`, `liver`) |
| `GET` | `/api/metadata/heart-fields` | None | Accepted image formats and upload limits for ECG |
| `GET` | `/api/metadata/kidney-fields` | None | Accepted image formats and upload limits for Kidney CT |
| `GET` | `/api/metadata/brain-fields` | None | Accepted image formats and upload limits for Brain MRI |
| `GET` | `/api/metadata/liver-fields` | None | Accepted image formats and upload limits for Liver CT |
| `POST` | `/api/predict/heart` | `multipart/form-data` (`file`, optional `patient_*`) | Electrocardiogram (ECG) 4-class risk screening |
| `POST` | `/api/predict/pneumonia` | `multipart/form-data` (`file`, optional `patient_*`) | Chest radiograph (X-ray) pulmonary infiltration screening |
| `POST` | `/api/predict/kidney` | `multipart/form-data` (`file`, optional `patient_*`) | Renal Computed Tomography (CT) 4-class lesion screening |
| `POST` | `/api/predict/brain` | `multipart/form-data` (`file`, optional `patient_*`) | Brain MRI 4-class tumor screening (`glioma`, `meningioma`, `notumor`, `pituitary`) |
| `POST` | `/api/predict/liver` | `multipart/form-data` (`file`, optional `patient_*`) | Hepatic CT binary screening (`Healthy`, `Hepatic_Steatosis`) |

---

## Running Automated Tests

Run the full test suite using `pytest`:

```bash
python -m pytest tests/ -v
```

All 17 automated tests verify:
1. Healthcheck and image upload metadata endpoints for all five disease modalities (`heart`, `pneumonia`, `kidney`, `brain`, `liver`).
2. Multipart image inference and report generation across Heart ECG, Pneumonia X-Ray, Kidney CT, Brain MRI, and Liver CT.
3. Service-layer image prediction routines, class mapping, and dynamic metadata loading.
4. Clinical knowledge base integrity in `app/data/diseases.json` across all five disease profiles.
5. Report builder output formatting, class-based risk overrides, and strict zero raw JSON integrity.

---

## Clinical Safety Notice

> **Important Notice**: This application is an artificial intelligence decision-support tool intended for preliminary health screening and educational evaluation. It does **not** constitute an official clinical diagnosis, nor does it replace the clinical judgment of a licensed healthcare provider, radiologist, cardiologist, or nephrologist. Patients with concerning symptoms or medical emergencies should seek immediate professional medical attention.
