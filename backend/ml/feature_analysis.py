import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from .preprocess import (
    load_raw_dataset, clean_dataset, ALL_FEATURES, NUMERICAL_FEATURES, 
    CATEGORICAL_FEATURES, TARGET_COLUMN, FEATURE_METADATA
)

# Clinical significance documentation for each feature
CLINICAL_SIGNIFICANCE = {
    "thal": "Nuclear stress test result indicating reversible ischemia or fixed myocardial scar tissue.",
    "cp": "Characteristic ischemic chest discomfort (typical angina vs. atypical/non-anginal pain).",
    "ca": "Number of major coronary vessels with >50% fluoroscopic luminal narrowing.",
    "thalach": "Inability to achieve age-predicted maximum heart rate indicates chronotropic incompetence.",
    "oldpeak": "Degree of ST segment depression during stress test reflecting exercise-induced myocardial ischemia.",
    "slope": "Downsloping or flat ST segment signifies severe multivessel coronary artery ischemia.",
    "exang": "Occurrence of angina during physical exertion correlates strongly with coronary stenosis.",
    "age": "Cardiovascular risk progressively increases with advancing age due to arterial stiffness.",
    "sex": "Men have higher early risk of coronary artery disease; post-menopausal women have elevated risk.",
    "trestbps": "Hypertension causes endothelial injury and accelerates coronary atherosclerotic plaque formation.",
    "chol": "Elevated LDL-C and serum cholesterol promote atheroma plaque deposition in coronary arteries.",
    "restecg": "Abnormal resting electrocardiogram (ST-T wave changes, left ventricular hypertrophy).",
    "fbs": "Fasting hyperglycemia >120 mg/dl is an established independent cardiovascular risk factor."
}


def compute_feature_analysis(df: pd.DataFrame = None) -> Dict[str, Any]:
    """
    Performs full statistical and ML feature analysis on the dataset:
    - Pearson correlation matrix
    - ANOVA F-score ranking (SelectKBest)
    - Mutual Information score ranking
    - Summary distribution statistics
    - Clinical rationale for each feature
    """
    if df is None:
        df = load_raw_dataset()
    df_clean = clean_dataset(df)
    
    X = df_clean[ALL_FEATURES]
    y = df_clean[TARGET_COLUMN].values.astype(int)
    
    # 1. Pearson Correlation Matrix
    corr_matrix = df_clean[ALL_FEATURES + [TARGET_COLUMN]].corr().round(4)
    corr_dict = corr_matrix.to_dict()
    
    # Correlation with target
    target_corr = corr_matrix[TARGET_COLUMN].drop(TARGET_COLUMN).to_dict()
    
    # 2. ANOVA F-Score ranking (SelectKBest)
    selector_f = SelectKBest(score_func=f_classif, k="all")
    selector_f.fit(X, y)
    f_scores = {col: round(float(score), 4) for col, score in zip(ALL_FEATURES, selector_f.scores_)}
    f_pvalues = {col: round(float(pval), 6) for col, pval in zip(ALL_FEATURES, selector_f.pvalues_)}
    
    # 3. Mutual Information ranking
    np.random.seed(42)
    mi_scores = mutual_info_classif(X, y, random_state=42)
    mi_dict = {col: round(float(score), 4) for col, score in zip(ALL_FEATURES, mi_scores)}
    
    # 4. Detailed Feature Summary
    feature_details = []
    for col in ALL_FEATURES:
        meta = FEATURE_METADATA.get(col, {})
        col_series = df_clean[col]
        abs_corr = abs(target_corr.get(col, 0.0))
        
        feature_details.append({
            "name": col,
            "label": meta.get("label", col),
            "type": meta.get("type", "unknown"),
            "target_correlation": round(target_corr.get(col, 0.0), 4),
            "abs_correlation": round(abs_corr, 4),
            "f_score": f_scores.get(col, 0.0),
            "f_pvalue": f_pvalues.get(col, 1.0),
            "mutual_info": mi_dict.get(col, 0.0),
            "clinical_significance": CLINICAL_SIGNIFICANCE.get(col, "Clinical parameter used in cardiac assessment."),
            "mean": round(float(col_series.mean()), 2) if col in NUMERICAL_FEATURES else None,
            "std": round(float(col_series.std()), 2) if col in NUMERICAL_FEATURES else None,
            "median": round(float(col_series.median()), 2) if col in NUMERICAL_FEATURES else None,
            "min": round(float(col_series.min()), 2),
            "max": round(float(col_series.max()), 2),
            "distribution": col_series.value_counts().to_dict() if col in CATEGORICAL_FEATURES else None
        })
        
    # Sort feature rankings by absolute correlation and F-score
    feature_details_sorted = sorted(feature_details, key=lambda x: x["abs_correlation"], reverse=True)
    
    # Heatmap matrix data formatted for frontend
    heatmap_data = []
    columns_list = ALL_FEATURES + [TARGET_COLUMN]
    for row_var in columns_list:
        row_vals = []
        for col_var in columns_list:
            row_vals.append({
                "x": col_var,
                "y": row_var,
                "value": round(float(corr_matrix.loc[row_var, col_var]), 3)
            })
        heatmap_data.append({"variable": row_var, "correlations": row_vals})
        
    return {
        "features": feature_details_sorted,
        "correlation_with_target": target_corr,
        "correlation_matrix": corr_dict,
        "heatmap_data": heatmap_data,
        "columns": columns_list,
        "top_features": [f["name"] for f in feature_details_sorted[:6]],
        "feature_selection_summary": (
            "All 13 clinically verified features are retained in the SVM model to maximize diagnostic specificity. "
            "Feature importance analysis reveals Thalassemia scan result, Chest pain type, Maximum heart rate (thalach), "
            "ST depression (oldpeak), and Number of major vessels (ca) exhibit the highest statistical association with "
            "coronary heart disease."
        )
    }


if __name__ == "__main__":
    analysis = compute_feature_analysis()
    print("Top features by target correlation:")
    for f in analysis["features"][:5]:
        print(f"- {f['name']} ({f['label']}): corr = {f['target_correlation']}, F-score = {f['f_score']}")
