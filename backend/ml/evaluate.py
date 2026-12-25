import os
import json
import numpy as np
from typing import Dict, Any, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    precision_recall_curve
)

EVALUATION_RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation_results.json")


def evaluate_model_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    model_name: str = "Support Vector Machine (SVC)",
    kernel: str = "rbf",
    hyperparameters: Optional[Dict[str, Any]] = None,
    train_accuracy: Optional[float] = None,
    cv_score_mean: Optional[float] = None,
    cv_score_std: Optional[float] = None
) -> Dict[str, Any]:
    """
    Computes rigorous academic and clinical evaluation metrics for binary classification.
    """
    y_true = np.array(y_true).astype(int)
    y_pred = np.array(y_pred).astype(int)
    
    # Core Metrics
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0)) # Sensitivity / TPR
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = map(int, cm.ravel())
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
        
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0 # True Negative Rate
    false_positive_rate = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    false_negative_rate = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    
    # Classification Report
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    
    # ROC AUC & Curves
    roc_auc = None
    roc_curve_points = []
    pr_curve_points = []
    
    if y_prob is not None:
        try:
            # If 2D probability array (shape [n_samples, 2]), extract class 1
            if len(y_prob.shape) == 2 and y_prob.shape[1] == 2:
                prob_pos = y_prob[:, 1]
            else:
                prob_pos = y_prob
                
            roc_auc = float(roc_auc_score(y_true, prob_pos))
            
            fpr, tpr, thresh = roc_curve(y_true, prob_pos)
            # Sample max 25 points for efficient UI rendering
            step = max(1, len(fpr) // 25)
            for i in range(0, len(fpr), step):
                roc_curve_points.append({
                    "fpr": round(float(fpr[i]), 4),
                    "tpr": round(float(tpr[i]), 4),
                    "threshold": round(float(thresh[i]), 4) if i < len(thresh) else 0.0
                })
            # Ensure endpoints
            if not any(p["fpr"] == 1.0 for p in roc_curve_points):
                roc_curve_points.append({"fpr": 1.0, "tpr": 1.0, "threshold": 0.0})
                
            p_prec, p_rec, _ = precision_recall_curve(y_true, prob_pos)
            pr_step = max(1, len(p_prec) // 25)
            for i in range(0, len(p_prec), pr_step):
                pr_curve_points.append({
                    "precision": round(float(p_prec[i]), 4),
                    "recall": round(float(p_rec[i]), 4)
                })
        except Exception as e:
            print(f"Warning: ROC curve computation error: {e}")
            roc_auc = None

    results = {
        "model_name": model_name,
        "kernel": kernel,
        "hyperparameters": hyperparameters or {},
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "specificity": round(specificity, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
            "train_accuracy": round(train_accuracy, 4) if train_accuracy is not None else None,
            "cv_score_mean": round(cv_score_mean, 4) if cv_score_mean is not None else None,
            "cv_score_std": round(cv_score_std, 4) if cv_score_std is not None else None
        },
        "confusion_matrix": {
            "raw": cm.tolist(),
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "total_tested": int(len(y_true))
        },
        "classification_report": {
            "class_0_no_disease": {
                "precision": round(report.get("0", {}).get("precision", 0.0), 4),
                "recall": round(report.get("0", {}).get("recall", 0.0), 4),
                "f1_score": round(report.get("0", {}).get("f1-score", 0.0), 4),
                "support": int(report.get("0", {}).get("support", 0))
            },
            "class_1_disease": {
                "precision": round(report.get("1", {}).get("precision", 0.0), 4),
                "recall": round(report.get("1", {}).get("recall", 0.0), 4),
                "f1_score": round(report.get("1", {}).get("f1-score", 0.0), 4),
                "support": int(report.get("1", {}).get("support", 0))
            },
            "macro_avg": {
                "precision": round(report.get("macro avg", {}).get("precision", 0.0), 4),
                "recall": round(report.get("macro avg", {}).get("recall", 0.0), 4),
                "f1_score": round(report.get("macro avg", {}).get("f1-score", 0.0), 4)
            },
            "weighted_avg": {
                "precision": round(report.get("weighted avg", {}).get("precision", 0.0), 4),
                "recall": round(report.get("weighted avg", {}).get("recall", 0.0), 4),
                "f1_score": round(report.get("weighted avg", {}).get("f1-score", 0.0), 4)
            }
        },
        "roc_curve": roc_curve_points,
        "precision_recall_curve": pr_curve_points,
        "diagnostic_interpretation": (
            f"The trained SVM classifier achieved a test accuracy of {round(accuracy * 100, 2)}% "
            f"with a Sensitivity (Recall) of {round(recall * 100, 2)}% and Specificity of {round(specificity * 100, 2)}%. "
            f"In clinical screening, high recall is vital to minimize False Negatives (FN = {fn})."
        )
    }
    
    return results


def save_evaluation_results(results: Dict[str, Any], path: str = EVALUATION_RESULTS_PATH):
    """Saves evaluation metrics into JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Evaluation results successfully saved to {path}")


def load_evaluation_results(path: str = EVALUATION_RESULTS_PATH) -> Dict[str, Any]:
    """Loads evaluation results from JSON."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Evaluation results not found at {path}. Run train.py first.")
    with open(path, "r") as f:
        return json.load(f)
