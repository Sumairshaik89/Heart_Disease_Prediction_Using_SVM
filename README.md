<<<<<<< HEAD
# ❤️ Heart Disease Prediction Using Support Vector Machine (SVM)

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.2+-61DAFB.svg)](https://react.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)

A complete, production-style, academic machine learning application for cardiovascular disease prediction using Support Vector Machines (SVM). Features leak-free preprocessing, hyperparameter optimization, a FastAPI REST API, a healthcare-themed React web dashboard, an interactive Streamlit ML experimentation lab, SQLite persistence, and Docker support.

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement & Objectives](#-problem-statement--objectives)
3. [System Architecture](#-system-architecture)
4. [Dataset & Clinical Features](#-dataset--clinical-features)
5. [Machine Learning Workflow](#-machine-learning-workflow)
6. [Support Vector Machine (SVM) Explained](#-support-vector-machine-svm-explained)
7. [Technology Stack](#-technology-stack)
8. [Project Structure](#-project-structure)
9. [Installation & Setup](#-installation--setup)
10. [Model Training](#-model-training)
11. [Running the Application](#-running-the-application)
12. [API Documentation](#-api-documentation)
13. [Running Tests](#-running-tests)
14. [Docker Deployment](#-docker-deployment)
15. [Limitations & Future Enhancements](#-limitations--future-enhancements)

---

## 🩺 Project Overview
Cardiovascular diseases are the leading cause of death globally. This project delivers an end-to-end predictive analytics platform that evaluates 13 physiological parameters (e.g., blood pressure, chest pain type, ST-segment depression, thallium nuclear scan) to assess coronary heart disease risk.

---

## 🎯 Problem Statement & Objectives
- **Objective 1:** Build a high-performance Support Vector Machine classifier with leak-free preprocessing to predict coronary artery disease.
- **Objective 2:** Ensure empirical reproducibility by calculating true test metrics (Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC) without hardcoding or synthetic figures.
- **Objective 3:** Expose an enterprise REST API using FastAPI and interactive UIs in React and Streamlit.

---

## 🏗️ System Architecture

```
                    ┌───────────────────────────┐
                    │     React 18 + Vite UI    │
                    │       (Port :5173)        │
                    └─────────────┬─────────────┘
                                  │ Axios HTTP
                                  ▼
                    ┌───────────────────────────┐
                    │      FastAPI Backend      │
                    │       (Port :8000)        │
                    └──────┬─────────────┬──────┘
                           │             │
              ┌────────────┴───┐     ┌───┴────────────┐
              ▼                ▼     ▼                ▼
      ┌───────────────┐ ┌───────────────┐   ┌───────────────────┐
      │ StandardScaler│ │ SVM (SVC RBF) │   │ SQLite Database   │
      │ Pipeline      │ │ Model Joblib  │   │ (Predictions Log) │
      └───────────────┘ └───────────────┘   └───────────────────┘
                                ▲
                                │
                    ┌───────────┴───────────────┐
                    │  Streamlit Analytics Lab  │
                    │       (Port :8501)        │
                    └───────────────────────────┘
```

---

## 📊 Dataset & Clinical Features
The project utilizes the canonical **Cleveland Heart Disease Dataset** from the UCI Machine Learning Repository (303 records, 13 features):

| Feature Name | Description | Type | Normal / Typical Range |
|---|---|---|---|
| `age` | Age in years | Numerical | 29 – 77 |
| `sex` | Biological sex | Categorical | 0 = Female, 1 = Male |
| `cp` | Chest pain type | Categorical | 0: Typical Angina, 1: Atypical, 2: Non-anginal, 3: Asymptomatic |
| `trestbps` | Resting blood pressure (mm Hg) | Numerical | 94 – 200 mm Hg |
| `chol` | Serum cholesterol (mg/dl) | Numerical | 126 – 564 mg/dl |
| `fbs` | Fasting blood sugar > 120 mg/dl | Categorical | 0 = False, 1 = True |
| `restecg` | Resting electrocardiographic results | Categorical | 0: Normal, 1: ST-T wave abnormality, 2: LVH |
| `thalach` | Maximum heart rate achieved | Numerical | 71 – 202 bpm |
| `exang` | Exercise-induced angina | Categorical | 0 = No, 1 = Yes |
| `oldpeak` | ST depression induced by exercise | Numerical | 0.0 – 6.2 mm |
| `slope` | Slope of peak exercise ST segment | Categorical | 0: Upsloping, 1: Flat, 2: Downsloping |
| `ca` | Major vessels colored by fluoroscopy | Categorical | 0 – 3 vessels |
| `thal` | Thallium nuclear stress test | Categorical | 1: Normal, 2: Fixed defect, 3: Reversible defect |
| `target` | Diagnosis of heart disease | Target | 0 = Absence, 1 = Presence |

---

## ⚙️ Machine Learning Workflow

1. **Data Acquisition:** Automatic download and verification of the Cleveland dataset.
2. **Preprocessing:** Handling missing values via median/mode imputation, duplicate removal, and validation.
3. **Leak-Free Splitting:** Stratified 80/20 train/test split.
4. **Feature Scaling:** `StandardScaler` fitted **only on the training split**.
5. **Model Optimization:** 5-fold cross-validated `GridSearchCV` over kernels (`rbf`, `linear`), regularization ($C$), and $\gamma$.
6. **Multi-Metric Evaluation:** Confusion matrix, Precision, Recall, Specificity, F1-Score, and ROC-AUC curve.
7. **Artifact Persistence:** Model weights (`svm_model.joblib`), scaler (`scaler.joblib`), and metrics (`evaluation_results.json`).

---

## 🧠 Support Vector Machine (SVM) Explained
- **Separating Hyperplane:** $w \cdot x + b = 0$
- **Margin Maximization:** SVM solves $\min \frac{1}{2} \|w\|^2 + C \sum \xi_i$ to maximize margin width $\frac{2}{\|w\|}$.
- **Support Vectors:** Boundary points that uniquely define the hyperplane orientation.
- **RBF Kernel:** $K(x, x') = \exp(-\gamma \|x - x'\|^2)$ maps inputs into higher-dimensional space where linear separation is achievable.

---

## 💻 Technology Stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy, SQLite
- **ML / Data Science:** Scikit-learn, Pandas, NumPy, Joblib, Matplotlib, Seaborn
- **Frontend:** React 18, Vite, React Router v6, Axios, Recharts, Lucide Icons
- **ML Analytics:** Streamlit, Plotly
- **DevOps:** Docker, Docker Compose

---

## 📂 Project Structure

```
heart-disease-svm/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI application entry
│   │   ├── config.py                # Environment & settings
│   │   ├── database.py              # SQLAlchemy engine & session
│   │   ├── models.py                # PredictionRecord SQLite model
│   │   ├── schemas.py               # Pydantic request/response schemas
│   │   ├── routes/
│   │   │   ├── health.py            # /api/health
│   │   │   ├── prediction.py        # /api/predict & /api/predictions/history
│   │   │   ├── model.py             # /api/model/metrics & /api/model/info
│   │   │   └── dataset.py           # /api/dataset/info & /api/features
│   │   └── services/
│   │       ├── prediction_service.py
│   │       ├── model_service.py
│   │       └── preprocessing_service.py
│   ├── ml/
│   │   ├── train.py                 # GridSearchCV SVM training pipeline
│   │   ├── preprocess.py            # Leak-free scaling & ColumnTransformer
│   │   ├── evaluate.py              # Academic metrics & ROC computation
│   │   ├── predict.py               # Production inference & risk analysis
│   │   └── feature_analysis.py      # Correlation & ANOVA F-score ranking
│   ├── data/
│   │   ├── prepare_data.py          # Dataset download & verification
│   │   └── heart.csv                # Cleveland dataset
│   ├── models/                      # Serialized artifacts
│   ├── tests/                       # Unit & integration tests
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── src/
│   │   ├── components/              # Navbar, Footer, MetricCard, PredictionResult
│   │   ├── pages/                   # Dashboard, Prediction, Performance, Dataset, History, About
│   │   ├── services/api.js          # Axios API client
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css                # Healthcare design system
│   ├── package.json
│   ├── vite.config.js
│   └── Dockerfile
│
├── streamlit/
│   ├── app.py                       # ML Experimentation & Analytics Lab
│   ├── requirements.txt
│   └── Dockerfile
│
├── docs/
│   ├── project_explanation.md       # Academic concept explanations
│   └── viva_questions.md            # 35 viva questions and answers
│
├── .env.example
├── .gitignore
├── docker-compose.yml
└── README.md
```

---

## 🚀 Installation & Setup

### 1. Prerequisites
- Python 3.11+
- Node.js 18+ and npm

### 2. Backend Setup
```bash
cd backend
python -m venv venv

# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Frontend Setup
```bash
cd ../frontend
npm install
```

### 4. Streamlit Setup
```bash
cd ../streamlit
pip install -r requirements.txt
```

---

## 🏋️ Model Training
Train the SVM model and generate all serialized artifacts:
```bash
cd backend
python -m ml.train
```

---

## ▶️ Running the Application

### Option A: Run Services Locally

**Terminal 1 — FastAPI Backend:**
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```
- API Root: `http://localhost:8000`
- Swagger Docs: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

**Terminal 2 — React Frontend:**
```bash
cd frontend
npm run dev
```
- React UI: `http://localhost:5173`

**Terminal 3 — Streamlit ML Lab:**
```bash
cd streamlit
streamlit run app.py
```
- Streamlit: `http://localhost:8501`

---

## 🐳 Docker Deployment

To launch all 3 microservices with a single command:
```bash
docker compose up --build
```

Access points:
- React UI: `http://localhost:5173`
- FastAPI Backend: `http://localhost:8000/docs`
- Streamlit Analytics: `http://localhost:8501`

---

## 🧪 Running Tests

Execute the automated test suite:
```bash
cd backend
pytest -v
```

Tests validate:
- Preprocessing leak prevention
- SVM model training and persistence
- Inference margin calculation
- Pydantic API request validation
- Health & database logging endpoints

---

## 📖 API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | System health check and model status |
| `GET` | `/api/model/info` | SVM architecture and hyperparameters |
| `GET` | `/api/model/metrics` | Verified test metrics and classification report |
| `GET` | `/api/evaluation/confusion-matrix` | Confusion matrix counts |
| `GET` | `/api/dataset/info` | Sample count and statistical distributions |
| `GET` | `/api/features` | Feature schemas and medical descriptions |
| `GET` | `/api/evaluation/feature-importance` | ANOVA F-scores and correlation |
| `POST` | `/api/predict` | Single patient risk inference |
| `POST` | `/api/predict/batch` | Batch patient inference |
| `GET` | `/api/predictions/history` | Stored prediction audit log |
| `DELETE`| `/api/predictions/history` | Clear audit log |
=======
# Heart_Disease_Prediction_Using_SVM
>>>>>>> 9667dc09802957bf40ea8f8ab63c4f35cfcdd984
