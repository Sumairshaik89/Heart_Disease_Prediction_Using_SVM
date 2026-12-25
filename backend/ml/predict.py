import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Union

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from ml.preprocess import MODELS_DIR, ALL_FEATURES, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, FEATURE_METADATA

MODEL_PATH = os.path.join(MODELS_DIR, "svm_model.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
CONFIG_PATH = os.path.join(MODELS_DIR, "feature_config.json")

# Flexible alias mapping from frontend/UI field names to dataset feature names
FIELD_ALIASES = {
    "age": "age",
    "sex": "sex",
    "gender": "sex",
    "cp": "cp",
    "chest_pain_type": "cp",
    "trestbps": "trestbps",
    "blood_pressure": "trestbps",
    "resting_blood_pressure": "trestbps",
    "chol": "chol",
    "cholesterol": "chol",
    "serum_cholesterol": "chol",
    "fbs": "fbs",
    "fasting_blood_sugar": "fbs",
    "restecg": "restecg",
    "resting_ecg": "restecg",
    "thalach": "thalach",
    "heart_rate": "thalach",
    "max_heart_rate": "thalach",
    "exang": "exang",
    "exercise_angina": "exang",
    "exercise_induced_angina": "exang",
    "oldpeak": "oldpeak",
    "st_depression": "oldpeak",
    "slope": "slope",
    "st_slope": "slope",
    "ca": "ca",
    "major_vessels": "ca",
    "thal": "thal",
    "thalassemia": "thal"
}


class HeartDiseasePredictor:
    """Production inference service for Heart Disease SVM model."""
    
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_config = None
        self.is_loaded = False
        self.load_artifacts()

    def load_artifacts(self):
        """Loads model and preprocessing artifacts if they exist."""
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(CONFIG_PATH):
            try:
                self.model = joblib.load(MODEL_PATH)
                self.preprocessor = joblib.load(SCALER_PATH)
                with open(CONFIG_PATH, "r") as f:
                    self.feature_config = json.load(f)
                self.is_loaded = True
                print("HeartDiseasePredictor: ML artifacts loaded successfully.")
            except Exception as e:
                print(f"Error loading ML artifacts: {e}")
                self.is_loaded = False
        else:
            print("HeartDiseasePredictor: Artifacts not found. Please train model first.")
            self.is_loaded = False

    def normalize_input(self, raw_input: Dict[str, Any]) -> Dict[str, Any]:
        """Maps incoming keys (aliases/snake_case) to standard dataset feature names."""
        normalized = {}
        for key, value in raw_input.items():
            canonical_key = FIELD_ALIASES.get(key.lower(), key.lower())
            if canonical_key in ALL_FEATURES:
                try:
                    normalized[canonical_key] = float(value)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid numeric value '{value}' for feature '{key}'.")
                    
        # Check for missing features and fill with defaults if applicable
        for feat in ALL_FEATURES:
            if feat not in normalized:
                default_val = FEATURE_METADATA.get(feat, {}).get("default", 0)
                normalized[feat] = float(default_val)
                
        return normalized

    def analyze_risk_factors(self, data: Dict[str, float]) -> List[Dict[str, str]]:
        """Identifies specific elevated clinical indicators for transparency and explainability."""
        factors = []
        if data.get("trestbps", 0) >= 140:
            factors.append({
                "factor": "Stage 2 Hypertension",
                "detail": f"Resting blood pressure {int(data['trestbps'])} mm Hg is above normal (<120 mm Hg)."
            })
        elif data.get("trestbps", 0) >= 130:
            factors.append({
                "factor": "Stage 1 Hypertension",
                "detail": f"Resting blood pressure {int(data['trestbps'])} mm Hg indicates elevated arterial tension."
            })
            
        if data.get("chol", 0) >= 240:
            factors.append({
                "factor": "High Serum Cholesterol",
                "detail": f"Cholesterol {int(data['chol'])} mg/dl exceeds desirable threshold (<200 mg/dl)."
            })
        elif data.get("chol", 0) >= 200:
            factors.append({
                "factor": "Borderline High Cholesterol",
                "detail": f"Cholesterol {int(data['chol'])} mg/dl is in borderline risk range."
            })

        if data.get("oldpeak", 0) >= 1.5:
            factors.append({
                "factor": "Significant ST Depression",
                "detail": f"Oldpeak {data['oldpeak']} mm reflects substantial exercise-induced myocardial ischemia."
            })

        if data.get("exang", 0) == 1:
            factors.append({
                "factor": "Exercise-Induced Angina",
                "detail": "Patient experienced ischemic chest pain upon physical stress."
            })

        if data.get("ca", 0) > 0:
            factors.append({
                "factor": "Fluoroscopic Vessel Occlusion",
                "detail": f"{int(data['ca'])} major coronary vessel(s) detected with significant stenosis."
            })

        if data.get("thal", 0) in [2, 3]:
            factors.append({
                "factor": "Abnormal Thallium Stress Scan",
                "detail": "Fixed or reversible perfusion defect observed on nuclear myocardial imaging."
            })

        if data.get("cp", 0) in [0, 1]:
            factors.append({
                "factor": "Anginal Chest Symptoms",
                "detail": "Chest discomfort symptoms characteristic of coronary artery disease."
            })

        return factors

    def predict(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes end-to-end inference on a single patient record:
        1. Normalizes and validates input
        2. Applies training preprocessor (StandardScaler)
        3. Runs SVM classification
        4. Calculates decision margin distance and calibrated probability
        5. Generates human-interpretable clinical report
        """
        if not self.is_loaded:
            self.load_artifacts()
            if not self.is_loaded:
                raise RuntimeError("SVM Model or Scaler not loaded. Please train the model first.")

        normalized_data = self.normalize_input(input_dict)
        
        # Build DataFrame with proper column order
        df_input = pd.DataFrame([normalized_data])[ALL_FEATURES]
        
        # Apply preprocessor (ColumnTransformer)
        X_scaled = self.preprocessor.transform(df_input)
        
        # Predict class
        prediction = int(self.model.predict(X_scaled)[0])
        
        # Predict probability if model supports it
        probability = None
        confidence_pct = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_scaled)[0]
            probability = float(probs[1]) # Probability of heart disease (class 1)
            confidence_pct = round(float(probs[prediction]) * 100, 2)
            
        # Decision function (distance from hyperplane)
        distance = None
        if hasattr(self.model, "decision_function"):
            distance = round(float(self.model.decision_function(X_scaled)[0]), 4)

        # Risk categorization
        if probability is not None:
            if probability >= 0.65:
                risk_level = "High Risk"
                status_color = "danger"
            elif probability >= 0.35:
                risk_level = "Moderate Risk"
                status_color = "warning"
            else:
                risk_level = "Low Risk"
                status_color = "success"
        else:
            risk_level = "High Risk" if prediction == 1 else "Low Risk"
            status_color = "danger" if prediction == 1 else "success"

        label = "Elevated Risk of Coronary Heart Disease" if prediction == 1 else "Low Risk of Coronary Heart Disease"
        
        risk_factors = self.analyze_risk_factors(normalized_data)
        
        message = (
            f"The SVM classifier predicts a {risk_level.lower()} profile with {confidence_pct if confidence_pct else 'N/A'}% "
            f"model certainty. Hyperplane margin distance: {distance if distance is not None else 'N/A'}."
        )

        patient_name = str(input_dict.get("patient_name", "Anonymous Patient") or "Anonymous Patient").strip()

        return {
            "prediction": prediction,
            "patient_name": patient_name,
            "label": label,
            "risk_level": risk_level,
            "status_color": status_color,
            "probability": round(probability, 4) if probability is not None else None,
            "confidence_percentage": confidence_pct,
            "distance_to_hyperplane": distance,
            "model_type": "Support Vector Machine (SVC)",
            "kernel": getattr(self.model, "kernel", "rbf"),
            "input_features": normalized_data,
            "risk_factors_detected": risk_factors,
            "summary_message": message
        }

    def predict_batch(self, patient_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Executes inference on a batch of patient records."""
        return [self.predict(p) for p in patient_list]


# Global singleton predictor instance
predictor = HeartDiseasePredictor()
