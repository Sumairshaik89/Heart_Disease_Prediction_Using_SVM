from fastapi import APIRouter, HTTPException, status
from typing import Dict, Any
from ..services.preprocessing_service import preprocessing_service
from ml.preprocess import FEATURE_METADATA, ALL_FEATURES

router = APIRouter(tags=["Dataset & Features"])


@router.get("/dataset/info", summary="Dataset Dimensions and Statistical Distribution")
def get_dataset_info():
    """
    Returns dataset characteristics: total samples, feature counts, class distribution, and summary statistics.
    """
    try:
        overview = preprocessing_service.get_dataset_overview()
        return overview
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error reading dataset: {str(e)}"
        )


@router.get("/features", summary="List Feature Schema, Types, and Metadata")
def get_features():
    """
    Returns all input feature definitions, allowed ranges, options, defaults, and medical descriptions.
    """
    return {
        "total_features": len(ALL_FEATURES),
        "features": ALL_FEATURES,
        "metadata": FEATURE_METADATA
    }


@router.get("/evaluation/feature-importance", summary="Feature Significance & Ranking")
def get_feature_importance():
    """
    Returns feature ranking based on Pearson correlation, ANOVA F-scores, Mutual Information, and clinical importance.
    """
    try:
        analysis = preprocessing_service.get_feature_analysis()
        return {
            "features": analysis["features"],
            "top_features": analysis["top_features"],
            "summary": analysis["feature_selection_summary"]
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error analyzing features: {str(e)}"
        )


@router.get("/evaluation/correlation", summary="Feature Correlation Matrix for Heatmap")
def get_correlation_matrix():
    """
    Returns full correlation matrix and heatmap data points for interactive dashboard visualization.
    """
    try:
        analysis = preprocessing_service.get_feature_analysis()
        return {
            "columns": analysis["columns"],
            "matrix": analysis["correlation_matrix"],
            "heatmap_data": analysis["heatmap_data"],
            "target_correlation": analysis["correlation_with_target"]
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating correlation matrix: {str(e)}"
        )
