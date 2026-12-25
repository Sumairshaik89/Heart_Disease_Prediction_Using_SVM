import os
import json
from typing import Dict, Any, Optional
from ..config import settings
from ml.evaluate import load_evaluation_results
from ml.preprocess import load_preprocessor, FEATURE_METADATA, ALL_FEATURES
from ml.predict import predictor


class ModelService:
    """Service to handle model metadata, evaluation reports, and status inspection."""

    def __init__(self):
        self.evaluation_path = settings.EVALUATION_PATH

    def get_model_status(self) -> Dict[str, Any]:
        """Returns loaded model information and status."""
        is_trained = predictor.is_loaded
        kernel = getattr(predictor.model, "kernel", "rbf") if predictor.model else "unknown"
        
        evaluation = None
        if os.path.exists(self.evaluation_path):
            try:
                evaluation = load_evaluation_results(self.evaluation_path)
            except Exception:
                evaluation = None

        return {
            "model_name": "Support Vector Machine (SVC)",
            "is_trained": is_trained,
            "kernel": kernel,
            "hyperparameters": evaluation.get("hyperparameters", {}) if evaluation else {},
            "metrics": evaluation.get("metrics", None) if evaluation else None,
            "features_count": len(ALL_FEATURES),
            "features_list": ALL_FEATURES,
            "feature_metadata": FEATURE_METADATA
        }

    def get_evaluation_metrics(self) -> Dict[str, Any]:
        """Returns complete evaluation results including confusion matrix, classification report, and ROC data."""
        if not os.path.exists(self.evaluation_path):
            raise FileNotFoundError("Model evaluation metrics not found. Model must be trained first.")
        return load_evaluation_results(self.evaluation_path)

    def get_confusion_matrix(self) -> Dict[str, Any]:
        """Returns confusion matrix with labels and true/false positive counts."""
        eval_data = self.get_evaluation_metrics()
        return eval_data.get("confusion_matrix", {})


model_service = ModelService()
