# Unified Cardio-Pulmonary AI Screening System

This project integrates two local datasets into one clinical decision-support web app:

- `chest_xray/`: labeled X-ray images for Pneumonia vs Normal classification.
- `heart.csv`: structured patient features for heart disease prediction.

The system is organized as a production-oriented FastAPI backend with a static responsive practitioner UI, independent model services, reproducible training scripts, metrics exports, and clear clinical disclaimers.

## Architecture

```mermaid
flowchart LR
  UI["Practitioner Web UI"] --> API["FastAPI API Layer"]
  API --> XraySvc["Pneumonia Inference Service"]
  API --> HeartSvc["Heart Risk Inference Service"]
  XraySvc --> XrayModel["TensorFlow X-ray Model"]
  HeartSvc --> HeartModel["scikit-learn Heart Pipeline"]
  TrainX["scripts/train_xray.py"] --> XrayModel
  TrainH["scripts/train_heart.py"] --> HeartModel
  TrainX --> Reports["reports/metrics"]
  TrainH --> Reports
```

## Model Choices

### Pneumonia Detection

`scripts/train_xray.py` trains a transfer-learning CNN using EfficientNetB0 by default. It uses resizing, augmentation, class weighting, early stopping, test-set evaluation, and threshold calibration to reduce false positives. The model is saved to `models/pneumonia_model.keras`, while the deployed decision threshold is saved to `models/pneumonia_metadata.json`.

The API accepts JPEG/PNG images, validates content type and size, runs preprocessing, and returns:

- predicted label
- confidence
- class probabilities
- practitioner-facing interpretation

Grad-CAM support is included in the service structure and can be extended by selecting a target convolutional layer for the saved architecture.

### Heart Disease Prediction

`scripts/train_heart.py` trains several tabular models and selects the best by ROC-AUC:

- Logistic Regression
- Random Forest
- Gradient Boosting

The final pipeline handles scaling and model inference together, then saves `models/heart_model.joblib`. It exports accuracy, F1-score, ROC-AUC, confusion matrix, classification report, and feature importance to `reports/heart_metrics.json`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train Models

Train the heart disease model:

```bash
python scripts/train_heart.py --data heart.csv
```

Train the pneumonia model:

```bash
python scripts/train_xray.py --data-dir chest_xray --epochs 10 --batch-size 32
```

To bias the operating point toward fewer normal X-rays being flagged as pneumonia, increase `--target-specificity`; to increase sensitivity, lower it.

For a quick smoke test of the X-ray pipeline:

```bash
python scripts/train_xray.py --data-dir chest_xray --epochs 1 --batch-size 16 --image-size 160
```

## Run the Application

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Deploy Frontend on Vercel

Vercel is best used for the static practitioner UI. Keep the TensorFlow/FastAPI backend on a Python-friendly host such as Render, Railway, Hugging Face Spaces, AWS, Azure, or GCP.

1. Push this repository to GitHub.
2. In Vercel, import the GitHub repository.
3. Keep the default root directory as the repository root.
4. Vercel will run:

```bash
npm run build
```

5. Set the Vercel environment variable `API_BASE_URL` to your deployed backend URL, for example:

```text
https://your-disease-api.onrender.com
```

6. Redeploy the Vercel project.

For local development, `frontend/config.js` leaves `API_BASE_URL` empty, so the UI calls the same-origin FastAPI routes at `/api/...`.

## API Endpoints

- `GET /api/health`: service and model status.
- `POST /api/predict/heart`: heart disease prediction from structured features.
- `POST /api/predict/pneumonia`: pneumonia prediction from an uploaded image.
- `GET /api/metadata/heart-fields`: UI metadata for heart form fields.

## Clinical Use Disclaimer

This system is intended for educational and prototyping use only. It does not diagnose disease, replace clinical judgment, or substitute for radiologist/cardiologist review. Predictions should be interpreted alongside patient history, examination, imaging quality, lab findings, and local clinical protocols.
