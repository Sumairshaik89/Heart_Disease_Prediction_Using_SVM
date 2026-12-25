import os
import pandas as pd
from typing import Dict, Any, Tuple
from ..config import settings
from ml.preprocess import (
    load_raw_dataset, inspect_dataset, clean_dataset,
    FEATURE_METADATA, ALL_FEATURES, NUMERICAL_FEATURES, CATEGORICAL_FEATURES
)
from ml.feature_analysis import compute_feature_analysis


class PreprocessingService:
    """Service to handle dataset inspection, feature analysis, and data validation."""

    def __init__(self):
        self.data_path = settings.DATA_PATH

    def get_dataset_overview(self) -> Dict[str, Any]:
        """Loads and returns structural metadata of dataset."""
        df = load_raw_dataset(self.data_path)
        stats = inspect_dataset(df)
        return {
            "total_records": stats["total_rows"],
            "total_features": len(ALL_FEATURES),
            "target_distribution": stats["target_distribution"],
            "missing_values_count": sum(stats["missing_values"].values()),
            "duplicate_rows": stats["duplicate_rows"],
            "numerical_features": NUMERICAL_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "summary_statistics": stats["summary_statistics"],
            "feature_metadata": FEATURE_METADATA
        }

    def get_feature_analysis(self) -> Dict[str, Any]:
        """Returns correlation matrix, feature importance, and clinical significance."""
        df = load_raw_dataset(self.data_path)
        return compute_feature_analysis(df)


preprocessing_service = PreprocessingService()
