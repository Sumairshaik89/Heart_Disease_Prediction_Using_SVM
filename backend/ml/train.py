import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Ensure package imports work when executed directly or as a module
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from ml.preprocess import (
    load_raw_dataset, prepare_train_test_data, save_preprocessing_artifacts,
    MODELS_DIR, DATA_PATH
)
from ml.evaluate import evaluate_model_performance, save_evaluation_results
from ml.feature_analysis import compute_feature_analysis
from data.prepare_data import download_and_prepare_dataset

MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "svm_model.joblib")


def train_svm_pipeline(
    data_path: str = DATA_PATH,
    tune_hyperparameters: bool = True,
    test_size: float = 0.2,
    random_state: int = 42
):
    """
    Complete reproducible ML training pipeline for Support Vector Machine (SVM):
    1. Ensures dataset exists
    2. Splits and scales features (strictly leak-free)
    3. Hyperparameter search over kernels and regularization C / gamma
    4. Evaluates on held-out test set
    5. Saves all artifacts (model, scaler, config, evaluation metrics)
    """
    print("=" * 60)
    print("HEART DISEASE PREDICTION — SVM MODEL TRAINING PIPELINE")
    print("=" * 60)
    
    # 1. Ensure dataset exists
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Downloading canonical dataset...")
        download_and_prepare_dataset()
        
    df = load_raw_dataset(data_path)
    print(f"Dataset loaded successfully: {df.shape[0]} samples, {df.shape[1]} columns.")
    
    # 2. Prepare train/test splits and fit preprocessor
    print(f"\nSplitting data (test_size={test_size}, random_state={random_state})...")
    X_train, X_test, y_train, y_test, preprocessor, feature_config = prepare_train_test_data(
        df, test_size=test_size, random_state=random_state
    )
    print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")
    print(f"Features: {len(feature_config['all_features'])}")
    
    # 3. Model Training & Hyperparameter Tuning
    if tune_hyperparameters:
        print("\nPerforming 5-fold Stratified Cross-Validation & Hyperparameter Tuning (GridSearchCV)...")
        param_grid = [
            {
                "kernel": ["rbf"],
                "C": [0.1, 1.0, 5.0, 10.0, 50.0],
                "gamma": ["scale", "auto", 0.01, 0.05, 0.1]
            },
            {
                "kernel": ["linear"],
                "C": [0.01, 0.1, 1.0, 5.0, 10.0]
            }
        ]
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        grid_search = GridSearchCV(
            estimator=SVC(probability=True, random_state=random_state),
            param_grid=param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
            verbose=1
        )
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        cv_mean = float(grid_search.best_score_)
        cv_std = float(grid_search.cv_results_["std_test_score"][grid_search.best_index_])
        print(f"Best Hyperparameters: {best_params}")
        print(f"Best 5-Fold Cross-Validation F1 Score: {cv_mean:.4f} (+/- {cv_std:.4f})")
    else:
        print("\nTraining standard RBF SVM classifier...")
        best_model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=random_state)
        best_model.fit(X_train, y_train)
        best_params = {"kernel": "rbf", "C": 1.0, "gamma": "scale"}
        cv_mean = None
        cv_std = None

    # 4. Evaluation
    print("\nEvaluating model on held-out test set (unseen data)...")
    train_pred = best_model.predict(X_train)
    train_acc = float(np.mean(train_pred == y_train))
    
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)
    
    eval_results = evaluate_model_performance(
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        model_name="Support Vector Classifier (SVC)",
        kernel=best_params.get("kernel", "rbf"),
        hyperparameters=best_params,
        train_accuracy=train_acc,
        cv_score_mean=cv_mean,
        cv_score_std=cv_std
    )
    
    # 5. Save Artifacts
    print("\nSaving trained artifacts...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    
    save_preprocessing_artifacts(preprocessor, feature_config)
    save_evaluation_results(eval_results)
    
    # Run feature analysis to generate correlation & importance data
    print("Computing feature importance and correlation matrix...")
    compute_feature_analysis(df)
    
    print("\n" + "=" * 60)
    print("TRAINING & EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Test Accuracy:  {eval_results['metrics']['accuracy'] * 100:.2f}%")
    print(f"Test Precision: {eval_results['metrics']['precision'] * 100:.2f}%")
    print(f"Test Recall:    {eval_results['metrics']['recall'] * 100:.2f}%")
    print(f"Test F1-Score:  {eval_results['metrics']['f1_score'] * 100:.2f}%")
    if eval_results['metrics']['roc_auc']:
        print(f"ROC AUC Score:  {eval_results['metrics']['roc_auc'] * 100:.2f}%")
    print(f"Confusion Matrix (TN, FP, FN, TP): {eval_results['confusion_matrix']}")
    print("=" * 60)
    
    return best_model, eval_results


if __name__ == "__main__":
    train_svm_pipeline()
