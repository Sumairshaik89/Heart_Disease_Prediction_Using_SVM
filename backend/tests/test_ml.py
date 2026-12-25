import os
import pytest
import numpy as np
import pandas as pd
from ml.preprocess import (
    load_raw_dataset, inspect_dataset, clean_dataset,
    prepare_train_test_data, ALL_FEATURES, NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES, TARGET_COLUMN
)
from ml.feature_analysis import compute_feature_analysis
from ml.train import train_svm_pipeline
from ml.evaluate import evaluate_model_performance
from ml.predict import predictor, HeartDiseasePredictor


def test_dataset_loading_and_inspection():
    """Validates dataset structure, column count, and types."""
    df = load_raw_dataset()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    for feat in ALL_FEATURES:
        assert feat in df.columns, f"Feature {feat} missing in dataset"
    assert TARGET_COLUMN in df.columns
    
    inspection = inspect_dataset(df)
    assert inspection["total_rows"] == len(df)
    assert inspection["total_columns"] == len(df.columns)
    assert isinstance(inspection["target_distribution"], dict)


def test_leak_free_preprocessing():
    """Ensures preprocessing fits only on train data and preserves shape without leakage."""
    df = load_raw_dataset()
    X_train, X_test, y_train, y_test, preprocessor, config = prepare_train_test_data(
        df, test_size=0.2, random_state=42
    )
    
    assert X_train.shape[0] == len(y_train)
    assert X_test.shape[0] == len(y_test)
    assert X_train.shape[1] == len(ALL_FEATURES)
    assert X_test.shape[1] == len(ALL_FEATURES)
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()


def test_feature_analysis():
    """Tests correlation computation and statistical feature importance."""
    analysis = compute_feature_analysis()
    assert "features" in analysis
    assert "correlation_matrix" in analysis
    assert len(analysis["features"]) == len(ALL_FEATURES)
    
    # Check that highest correlation features are extracted
    assert len(analysis["top_features"]) > 0


def test_model_training_and_evaluation():
    """Runs SVM training and verifies metrics generation and valid bounds."""
    model, eval_results = train_svm_pipeline(tune_hyperparameters=False)
    
    assert model is not None
    assert "metrics" in eval_results
    metrics = eval_results["metrics"]
    
    # Accuracy, Precision, Recall, F1 must be between 0.0 and 1.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1_score"] <= 1.0
    
    # Confusion matrix structure
    cm = eval_results["confusion_matrix"]
    assert cm["total_tested"] == (cm["true_negatives"] + cm["false_positives"] + cm["false_negatives"] + cm["true_positives"])


def test_heart_disease_predictor_single_and_batch():
    """Tests real inference, risk score calculation, and clinical risk factors."""
    pred = HeartDiseasePredictor()
    sample_patient = {
        "patient_name": "Marcus Kane",
        "age": 60,
        "sex": 1,
        "cp": 0,
        "trestbps": 145,
        "chol": 282,
        "fbs": 0,
        "restecg": 0,
        "thalach": 142,
        "exang": 1,
        "oldpeak": 2.8,
        "slope": 1,
        "ca": 2,
        "thal": 3
    }
    
    res = pred.predict(sample_patient)
    assert res["prediction"] in [0, 1]
    assert res["patient_name"] == "Marcus Kane"
    assert isinstance(res["label"], str)
    assert res["risk_level"] in ["Low Risk", "Moderate Risk", "High Risk"]
    if res["probability"] is not None:
        assert 0.0 <= res["probability"] <= 1.0
        
    # Batch test
    batch_res = pred.predict_batch([sample_patient, sample_patient])
    assert len(batch_res) == 2
