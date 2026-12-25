from fastapi import APIRouter, HTTPException, status
from typing import Dict, Any
from ..schemas import ModelInfoResponse
from ..services.model_service import model_service

router = APIRouter(tags=["Model & Evaluation"])


@router.get("/model/info", response_model=ModelInfoResponse, summary="SVM Model Overview & Architecture")
def get_model_info():
    """
    Returns information regarding the active SVM model, hyperparameters, kernel, and features.
    """
    try:
        info = model_service.get_model_status()
        return info
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving model info: {str(e)}"
        )


@router.get("/model/metrics", summary="Model Performance Metrics & Classification Report")
def get_model_metrics():
    """
    Returns verified academic evaluation metrics calculated on the held-out test dataset:
    Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score, and ROC AUC.
    """
    try:
        metrics = model_service.get_evaluation_metrics()
        return metrics
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving metrics: {str(e)}"
        )


@router.get("/evaluation/confusion-matrix", summary="Confusion Matrix Breakdown")
def get_confusion_matrix():
    """
    Returns True Positives, True Negatives, False Positives, and False Negatives from test evaluation.
    """
    try:
        cm_data = model_service.get_confusion_matrix()
        return cm_data
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving confusion matrix: {str(e)}"
        )
