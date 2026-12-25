import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "heart.csv")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
CONFIG_PATH = os.path.join(MODELS_DIR, "feature_config.json")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")

# Human-readable feature metadata and descriptions
FEATURE_METADATA = {
    "age": {
        "label": "Age",
        "type": "numerical",
        "unit": "years",
        "min": 20,
        "max": 100,
        "default": 55,
        "description": "Patient age in years"
    },
    "sex": {
        "label": "Sex / Gender",
        "type": "categorical",
        "options": [
            {"value": 1, "label": "Male"},
            {"value": 0, "label": "Female"}
        ],
        "default": 1,
        "description": "Biological sex of the patient"
    },
    "cp": {
        "label": "Chest Pain Type",
        "type": "categorical",
        "options": [
            {"value": 0, "label": "Typical Angina (Substernal chest pressure on exertion)"},
            {"value": 1, "label": "Atypical Angina (Pain not typical for angina)"},
            {"value": 2, "label": "Non-anginal Pain (Sharp, stabbing, or pleuritic pain)"},
            {"value": 3, "label": "Asymptomatic (No symptoms/silent ischemia)"}
        ],
        "default": 0,
        "description": "Type of chest pain experienced by patient"
    },
    "trestbps": {
        "label": "Resting Blood Pressure",
        "type": "numerical",
        "unit": "mm Hg",
        "min": 80,
        "max": 220,
        "default": 130,
        "description": "Resting blood pressure on hospital admission"
    },
    "chol": {
        "label": "Serum Cholesterol",
        "type": "numerical",
        "unit": "mg/dl",
        "min": 100,
        "max": 600,
        "default": 240,
        "description": "Total serum cholesterol level in mg/dl"
    },
    "fbs": {
        "label": "Fasting Blood Sugar > 120 mg/dl",
        "type": "categorical",
        "options": [
            {"value": 0, "label": "False (<= 120 mg/dl)"},
            {"value": 1, "label": "True (> 120 mg/dl)"}
        ],
        "default": 0,
        "description": "Whether fasting blood sugar is greater than 120 mg/dl"
    },
    "restecg": {
        "label": "Resting ECG Results",
        "type": "categorical",
        "options": [
            {"value": 0, "label": "Normal"},
            {"value": 1, "label": "ST-T wave abnormality (inversions/elevations)"},
            {"value": 2, "label": "Left ventricular hypertrophy (Estes criteria)"}
        ],
        "default": 0,
        "description": "Resting electrocardiographic results"
    },
    "thalach": {
        "label": "Maximum Heart Rate Achieved",
        "type": "numerical",
        "unit": "bpm",
        "min": 60,
        "max": 230,
        "default": 150,
        "description": "Maximum heart rate achieved during exercise stress test"
    },
    "exang": {
        "label": "Exercise-Induced Angina",
        "type": "categorical",
        "options": [
            {"value": 0, "label": "No"},
            {"value": 1, "label": "Yes"}
        ],
        "default": 0,
        "description": "Whether exercise induces angina pain"
    },
    "oldpeak": {
        "label": "ST Depression (Oldpeak)",
        "type": "numerical",
        "unit": "mm",
        "min": 0.0,
        "max": 7.0,
        "default": 1.0,
        "description": "ST depression induced by exercise relative to rest"
    },
    "slope": {
        "label": "Slope of Peak Exercise ST Segment",
        "type": "categorical",
        "options": [
            {"value": 0, "label": "Upsloping (Normal response)"},
            {"value": 1, "label": "Flat (Common in coronary ischemia)"},
            {"value": 2, "label": "Downsloping (High likelihood of severe ischemia)"}
        ],
        "default": 1,
        "description": "Slope of peak exercise ST segment on ECG"
    },
    "ca": {
        "label": "Major Vessels Colored by Fluoroscopy",
        "type": "categorical",
        "options": [
            {"value": 0, "label": "0 vessels"},
            {"value": 1, "label": "1 vessel"},
            {"value": 2, "label": "2 vessels"},
            {"value": 3, "label": "3 vessels"}
        ],
        "default": 0,
        "description": "Number of major blood vessels (0-3) colored by fluoroscopy"
    },
    "thal": {
        "label": "Thalassemia Scan",
        "type": "categorical",
        "options": [
            {"value": 1, "label": "Normal defect"},
            {"value": 2, "label": "Fixed defect (No blood flow in part of heart)"},
            {"value": 3, "label": "Reversible defect (Blood flow observed but not normal)"}
        ],
        "default": 2,
        "description": "Thallium heart scan nuclear stress test result"
    }
}

NUMERICAL_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
TARGET_COLUMN = "target"
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_raw_dataset(csv_path: str = DATA_PATH) -> pd.DataFrame:
    """Loads dataset from CSV, raises error if not found."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Run prepare_data.py first.")
    df = pd.read_csv(csv_path)
    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspects dataset statistics, types, missing values, duplicates, and distributions."""
    missing = df.isnull().sum().to_dict()
    duplicates = int(df.duplicated().sum())
    
    target_dist = df[TARGET_COLUMN].value_counts().to_dict() if TARGET_COLUMN in df.columns else {}
    
    summary_stats = df.describe().to_dict()
    
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    
    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "missing_values": missing,
        "duplicate_rows": duplicates,
        "target_distribution": target_dist,
        "data_types": dtypes,
        "summary_statistics": summary_stats,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans dataset: removes duplicates, imputes any missing values, checks valid boundaries."""
    df_clean = df.copy()
    
    # Remove exact duplicate rows if any
    df_clean = df_clean.drop_duplicates()
    
    # Impute missing values defensively
    for col in df_clean.columns:
        if df_clean[col].isnull().sum() > 0:
            if col in NUMERICAL_FEATURES:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
                
    # Ensure binary target
    if TARGET_COLUMN in df_clean.columns:
        if df_clean[TARGET_COLUMN].max() > 1:
            df_clean[TARGET_COLUMN] = (df_clean[TARGET_COLUMN] > 0).astype(int)
            
    return df_clean


def build_preprocessor() -> ColumnTransformer:
    """Creates a ColumnTransformer to scale numerical features and pass through categorical features."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", "passthrough", CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )
    return preprocessor


def prepare_train_test_data(
    df: pd.DataFrame, 
    test_size: float = 0.2, 
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, Dict[str, Any]]:
    """
    Separates target, splits into train/test with stratification,
    fits preprocessor ONLY on training data (preventing data leakage),
    and transforms both train and test sets.
    """
    df_clean = clean_dataset(df)
    
    # Ensure all required features are present
    missing_cols = [c for c in ALL_FEATURES if c not in df_clean.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns in dataset: {missing_cols}")
        
    if TARGET_COLUMN not in df_clean.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    X = df_clean[ALL_FEATURES]
    y = df_clean[TARGET_COLUMN].values.astype(int)
    
    # Stratified split to preserve class ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Fit scaler/preprocessor ONLY on training data
    preprocessor = build_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    
    # Build feature configuration
    feature_config = {
        "all_features": ALL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "metadata": FEATURE_METADATA,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "test_size": test_size,
        "random_state": random_state
    }
    
    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor, feature_config


def save_preprocessing_artifacts(preprocessor: ColumnTransformer, feature_config: Dict[str, Any]):
    """Saves fitted preprocessor and feature configuration JSON."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(preprocessor, SCALER_PATH)
    with open(CONFIG_PATH, "w") as f:
        json.dump(feature_config, f, indent=4)
    print(f"Preprocessor saved to {SCALER_PATH}")
    print(f"Feature config saved to {CONFIG_PATH}")


def load_preprocessor() -> Tuple[ColumnTransformer, Dict[str, Any]]:
    """Loads fitted preprocessor and feature config."""
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found at {SCALER_PATH}. Train the model first.")
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"Feature config not found at {CONFIG_PATH}. Train the model first.")
    
    preprocessor = joblib.load(SCALER_PATH)
    with open(CONFIG_PATH, "r") as f:
        feature_config = json.load(f)
    return preprocessor, feature_config
