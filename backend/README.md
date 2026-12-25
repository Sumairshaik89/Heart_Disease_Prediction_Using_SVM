# CardioSVM — FastAPI Backend & Machine Learning Engine

## Overview
This backend service implements the machine learning pipeline, data preprocessing, Support Vector Machine (SVM) training and inference, SQLite database logging, and REST API endpoints.

## Architecture
- `app/`: FastAPI application, Pydantic schemas, routes, and services.
- `ml/`: Preprocessing, model training, evaluation, inference, and feature analysis modules.
- `data/`: Dataset acquisition and preprocessing scripts (`prepare_data.py`).
- `models/`: Serialized model artifacts (`svm_model.joblib`, `scaler.joblib`, `feature_config.json`).
- `tests/`: Automated test suite for ML and API endpoints.

## Run Commands
```bash
# Setup Virtual Environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate # Linux/Mac

# Install Dependencies
pip install -r requirements.txt

# Download Dataset and Train SVM Model
python -m ml.train

# Run API Server
uvicorn app.main:app --reload --port 8000

# Run Automated Test Suite
pytest -v
```
