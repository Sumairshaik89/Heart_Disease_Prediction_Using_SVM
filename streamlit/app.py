import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st

# Setup page config
st.set_page_config(
    page_title="SVM Heart Disease Analytics & Experimentation Lab",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Connect to backend ML module
STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(STREAMLIT_DIR)
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from ml.preprocess import (
    load_raw_dataset, inspect_dataset, clean_dataset,
    prepare_train_test_data, ALL_FEATURES, NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES, TARGET_COLUMN, FEATURE_METADATA
)
from ml.evaluate import evaluate_model_performance
from ml.feature_analysis import compute_feature_analysis
from ml.predict import predictor

# Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .risk-high {
        background-color: #fee2e2;
        border-left: 5px solid #ef4444;
        padding: 1rem;
        border-radius: 8px;
    }
    .risk-low {
        background-color: #dcfce7;
        border-left: 5px solid #22c55e;
        padding: 1rem;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.image("https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=300&q=80", use_column_width=True)
st.sidebar.title("❤️ SVM Heart Analytics")
st.sidebar.markdown("**Machine Learning Experimentation Lab**")

menu = st.sidebar.radio(
    "Navigation Modules",
    [
        "1. Overview & Architecture",
        "2. Dataset Explorer",
        "3. Data Preprocessing",
        "4. SVM Model Training",
        "5. Model Evaluation",
        "6. Prediction Testing",
        "7. Feature Importance Analysis"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Academic Project:**\n"
    "Heart Disease Prediction using Support Vector Machine (SVM).\n\n"
    "**Dataset:** Cleveland Heart Disease (UCI/Kaggle)"
)

# Helper function to get dataset
@st.cache_data
def get_cached_data():
    try:
        return load_raw_dataset()
    except Exception:
        # Fallback if not yet created
        from data.prepare_data import download_and_prepare_dataset
        return download_and_prepare_dataset()

df_raw = get_cached_data()

# -------------------------------------------------------------
# MODULE 1: OVERVIEW & ARCHITECTURE
# -------------------------------------------------------------
if menu == "1. Overview & Architecture":
    st.markdown('<div class="main-header">Heart Disease Prediction using Support Vector Machine (SVM)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Academic ML Analytics & Model Experimentation Platform</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Patient Records", f"{len(df_raw)}")
    with col2:
        st.metric("Clinical Features", f"{len(ALL_FEATURES)}")
    with col3:
        st.metric("Algorithm", "SVM (RBF / Linear)")
    with col4:
        st.metric("Target", "Heart Disease (0 or 1)")

    st.markdown("---")
    st.subheader("📌 Project Pipeline Workflow")
    st.code("""
Patient Dataset (Cleveland UCI)
      ↓
Data Preprocessing (Imputation, Cleaning, Validation)
      ↓
Leak-Free Train/Test Split (Stratified 80/20)
      ↓
Feature Scaling (StandardScaler fitted ONLY on Train Set)
      ↓
SVM Training & Hyperparameter Tuning (GridSearchCV C, Gamma, Kernel)
      ↓
Multi-Metric Evaluation (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC)
      ↓
Production Deployment (FastAPI REST Backend + React UI + Streamlit Analytics)
    """, language="text")

    st.subheader("💡 Why Support Vector Machine (SVM) for Cardiovascular Analytics?")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        - **Optimal Margin Maximization:** SVM creates an optimal separating hyperplane with maximum geometric margin, reducing misclassification risk.
        - **High-Dimensional Effectiveness:** Excellent generalization even with complex physiological interactions.
        - **Non-Linear Kernel Trick:** Projects nonlinear cardiovascular variables into higher-dimensional Hilbert space where classes become linearly separable.
        """)
    with col_b:
        st.markdown("""
        - **Robust Against Overfitting:** Regularization parameter $C$ strictly controls the trade-off between margin size and training error.
        - **Support Vectors:** Classification relies only on critical boundary instances rather than entire dataset memory.
        - **Deterministic Global Optimum:** SVM optimization solves a convex quadratic programming problem with a unique global minimum.
        """)

# -------------------------------------------------------------
# MODULE 2: DATASET EXPLORER
# -------------------------------------------------------------
elif menu == "2. Dataset Explorer":
    st.markdown('<div class="main-header">Dataset Exploration & Quality Inspection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Inspect raw clinical patient data and statistical distributions</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📊 Data Table & Summary", "📈 Visual Distributions", "📁 Upload Custom CSV"])
    
    with tab1:
        st.write("### Patient Dataset Records")
        st.dataframe(df_raw, use_container_width=True)
        
        st.write("### Summary Statistics")
        st.dataframe(df_raw.describe().round(2), use_container_width=True)
        
        st.write("### Missing Values & Data Types")
        info_df = pd.DataFrame({
            "Data Type": df_raw.dtypes.astype(str),
            "Missing Count": df_raw.isnull().sum(),
            "Unique Values": df_raw.nunique()
        })
        st.dataframe(info_df, use_container_width=True)

    with tab2:
        st.write("### Target Class Distribution")
        target_counts = df_raw[TARGET_COLUMN].value_counts().rename({0: "No Heart Disease (0)", 1: "Heart Disease (1)"})
        st.bar_chart(target_counts)
        
        feature_to_plot = st.selectbox("Select numerical feature for distribution plot:", NUMERICAL_FEATURES)
        st.bar_chart(df_raw.groupby(TARGET_COLUMN)[feature_to_plot].mean())
        st.caption(f"Mean value of {feature_to_plot} grouped by Target (0: Healthy, 1: Disease)")

    with tab3:
        uploaded_file = st.file_uploader("Upload a custom heart disease CSV for inspection:", type=["csv"])
        if uploaded_file is not None:
            custom_df = pd.read_csv(uploaded_file)
            st.success(f"Custom file loaded! Shape: {custom_df.shape}")
            st.dataframe(custom_df.head())

# -------------------------------------------------------------
# MODULE 3: DATA PREPROCESSING
# -------------------------------------------------------------
elif menu == "3. Data Preprocessing":
    st.markdown('<div class="main-header">Data Preprocessing & Leak-Free Pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Inspection of cleaning, splitting, and scaling stages</div>', unsafe_allow_html=True)

    df_clean = clean_dataset(df_raw)
    st.success(f"Cleaned dataset rows: {len(df_clean)} | Duplicates dropped: {len(df_raw) - len(df_clean)}")

    col1, col2 = st.columns(2)
    with col1:
        test_pct = st.slider("Select Test Split Percentage:", min_value=10, max_value=40, value=20, step=5)
    with col2:
        seed = st.number_input("Random State Seed:", value=42, step=1)

    X_train, X_test, y_train, y_test, preprocessor, config = prepare_train_test_data(
        df_clean, test_size=test_pct/100.0, random_state=seed
    )

    st.write(f"**Training Set Size:** `{X_train.shape[0]}` samples | **Test Set Size:** `{X_test.shape[0]}` samples")
    
    st.subheader("StandardScaler Transformation Preview (Train vs Scaled)")
    col_feat1, col_feat2 = st.columns(2)
    with col_feat1:
        st.write("#### Raw Numerical Features (Before Scaling)")
        st.dataframe(df_clean[NUMERICAL_FEATURES].head(5))
    with col_feat2:
        st.write("#### Transformed Features (Mean ≈ 0, Std ≈ 1)")
        st.dataframe(pd.DataFrame(X_train[:, :len(NUMERICAL_FEATURES)], columns=NUMERICAL_FEATURES).head(5).round(3))

# -------------------------------------------------------------
# MODULE 4: SVM MODEL TRAINING
# -------------------------------------------------------------
elif menu == "4. SVM Model Training":
    st.markdown('<div class="main-header">Interactive SVM Model Training & Tuning</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Train SVM with custom kernels and regularization hyperparameters</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        kernel = st.selectbox("SVM Kernel:", ["rbf", "linear", "poly", "sigmoid"], index=0)
        c_val = st.slider("Regularization Parameter (C):", min_value=0.01, max_value=50.0, value=1.0, step=0.1)
    with col2:
        gamma = st.selectbox("Kernel Gamma:", ["scale", "auto", "0.01", "0.05", "0.1", "1.0"], index=0)
        cv_folds = st.slider("Cross-Validation Folds:", min_value=3, max_value=10, value=5)

    if gamma not in ["scale", "auto"]:
        gamma = float(gamma)

    if st.button("🚀 Train SVM Classifier Now"):
        with st.spinner("Training Support Vector Machine..."):
            X_train, X_test, y_train, y_test, preprocessor, config = prepare_train_test_data(df_raw)
            
            svm = SVC(kernel=kernel, C=c_val, gamma=gamma, probability=True, random_state=42)
            
            # Stratified K-Fold CV
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            cv_scores = cross_val_score(svm, X_train, y_train, cv=cv, scoring="accuracy")
            
            # Fit on full training set
            svm.fit(X_train, y_train)
            
            # Test predictions
            y_pred = svm.predict(X_test)
            y_prob = svm.predict_proba(X_test)
            
            results = evaluate_model_performance(
                y_true=y_test,
                y_pred=y_pred,
                y_prob=y_prob,
                model_name=f"SVC ({kernel.upper()})",
                kernel=kernel,
                hyperparameters={"C": c_val, "gamma": str(gamma), "kernel": kernel},
                cv_score_mean=float(np.mean(cv_scores)),
                cv_score_std=float(np.std(cv_scores))
            )
            
            st.session_state["custom_results"] = results
            st.success(f"Model trained successfully! Test Accuracy: {results['metrics']['accuracy']*100:.2f}%")

    if "custom_results" in st.session_state:
        res = st.session_state["custom_results"]
        st.markdown("---")
        st.subheader("Training Metrics Summary")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{res['metrics']['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{res['metrics']['precision']*100:.2f}%")
        m3.metric("Recall (Sens.)", f"{res['metrics']['recall']*100:.2f}%")
        m4.metric("Specificity", f"{res['metrics']['specificity']*100:.2f}%")
        m5.metric("F1-Score", f"{res['metrics']['f1_score']*100:.2f}%")

# -------------------------------------------------------------
# MODULE 5: MODEL EVALUATION
# -------------------------------------------------------------
elif menu == "5. Model Evaluation":
    st.markdown('<div class="main-header">Academic Model Evaluation & Clinical Metrics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Confusion matrix, classification report, and ROC diagnostics</div>', unsafe_allow_html=True)

    # Load from file or trained state
    try:
        from ml.evaluate import load_evaluation_results
        eval_data = load_evaluation_results()
    except Exception:
        # Fallback train
        from ml.train import train_svm_pipeline
        _, eval_data = train_svm_pipeline(tune_hyperparameters=False)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test Accuracy", f"{eval_data['metrics']['accuracy']*100:.2f}%")
    col2.metric("Test Precision", f"{eval_data['metrics']['precision']*100:.2f}%")
    col3.metric("Sensitivity / Recall", f"{eval_data['metrics']['recall']*100:.2f}%")
    col4.metric("F1-Score", f"{eval_data['metrics']['f1_score']*100:.2f}%")

    st.markdown("---")
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Confusion Matrix Breakdown")
        cm = eval_data["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                [f"TN: {cm['true_negatives']}", f"FP: {cm['false_positives']}"],
                [f"FN: {cm['false_negatives']}", f"TP: {cm['true_positives']}"]
            ],
            index=["Actual Negative (Healthy)", "Actual Positive (Disease)"],
            columns=["Predicted Healthy (0)", "Predicted Disease (1)"]
        )
        st.dataframe(cm_df, use_container_width=True)
        st.info(
            f"**True Negatives (TN):** {cm['true_negatives']} | **True Positives (TP):** {cm['true_positives']}\n\n"
            f"**False Positives (FP):** {cm['false_positives']} | **False Negatives (FN):** {cm['false_negatives']}"
        )

    with c_right:
        st.subheader("Classification Report (Per Class)")
        rep = eval_data["classification_report"]
        rep_df = pd.DataFrame({
            "Class": ["0 (Healthy)", "1 (Heart Disease)", "Weighted Avg"],
            "Precision": [rep["class_0_no_disease"]["precision"], rep["class_1_disease"]["precision"], rep["weighted_avg"]["precision"]],
            "Recall": [rep["class_0_no_disease"]["recall"], rep["class_1_disease"]["recall"], rep["weighted_avg"]["recall"]],
            "F1-Score": [rep["class_0_no_disease"]["f1_score"], rep["class_1_disease"]["f1_score"], rep["weighted_avg"]["f1_score"]]
        })
        st.dataframe(rep_df.set_index("Class"), use_container_width=True)

    st.markdown("---")
    st.subheader("ROC Curve Data Points")
    roc_points = eval_data.get("roc_curve", [])
    if roc_points:
        roc_df = pd.DataFrame(roc_points)
        st.line_chart(roc_df.set_index("fpr")["tpr"])
        st.caption("Receiver Operating Characteristic (ROC): True Positive Rate vs False Positive Rate")

    # Download evaluation JSON
    st.download_button(
        "📥 Download Evaluation Results JSON",
        data=json.dumps(eval_data, indent=4),
        file_name="svm_heart_disease_evaluation.json",
        mime="application/json"
    )

# -------------------------------------------------------------
# MODULE 6: PREDICTION TESTING
# -------------------------------------------------------------
elif menu == "6. Prediction Testing":
    st.markdown('<div class="main-header">Live Patient Risk Prediction Simulation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Test new clinical profiles with the trained SVM model</div>', unsafe_allow_html=True)

    with st.form("patient_form"):
        st.subheader("1. Patient Profile & Demographics")
        patient_name = st.text_input("Patient Full Name / Record ID:", value="Robert Vance")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            age = st.slider("Age (years):", 20, 95, 56)
            sex = st.selectbox("Sex:", [("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
        with f_col2:
            cp = st.selectbox("Chest Pain Type:", [
                ("0: Typical Angina", 0),
                ("1: Atypical Angina", 1),
                ("2: Non-anginal Pain", 2),
                ("3: Asymptomatic", 3)
            ], format_func=lambda x: x[0])[1]
            trestbps = st.slider("Resting Blood Pressure (mm Hg):", 90, 210, 135)

        st.subheader("2. Cardiovascular Parameters")
        f_col3, f_col4 = st.columns(2)
        with f_col3:
            chol = st.slider("Serum Cholesterol (mg/dl):", 120, 560, 240)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl:", [("False (<=120)", 0), ("True (>120)", 1)], format_func=lambda x: x[0])[1]
            restecg = st.selectbox("Resting ECG:", [
                ("0: Normal", 0),
                ("1: ST-T Wave Abnormality", 1),
                ("2: Left Ventricular Hypertrophy", 2)
            ], format_func=lambda x: x[0])[1]
        with f_col4:
            thalach = st.slider("Maximum Heart Rate Achieved (bpm):", 70, 210, 150)
            exang = st.selectbox("Exercise-Induced Angina:", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
            oldpeak = st.slider("ST Depression (Oldpeak in mm):", 0.0, 6.0, 1.2, step=0.1)

        st.subheader("3. Nuclear & Fluoroscopy Tests")
        f_col5, f_col6 = st.columns(2)
        with f_col5:
            slope = st.selectbox("Slope of Peak Exercise ST:", [
                ("0: Upsloping", 0),
                ("1: Flat", 1),
                ("2: Downsloping", 2)
            ], format_func=lambda x: x[0])[1]
        with f_col6:
            ca = st.selectbox("Major Vessels Colored (0-3):", [0, 1, 2, 3], index=0)
            thal = st.selectbox("Thallium Scan:", [
                ("1: Normal Defect", 1),
                ("2: Fixed Defect", 2),
                ("3: Reversible Defect", 3)
            ], format_func=lambda x: x[0])[1]

        submit = st.form_submit_button("🩺 Run SVM Prediction")

    if submit:
        sample = {
            "patient_name": patient_name,
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
        }
        res = predictor.predict(sample)

        st.markdown("---")
        st.subheader(f"Prediction Result for: {res.get('patient_name', 'Patient')}")
        
        if res["prediction"] == 1:
            st.markdown(f"""
            <div class="risk-high">
                <h3>⚠️ {res['label']}</h3>
                <p><strong>Risk Level:</strong> {res['risk_level']} | <strong>Confidence:</strong> {res['confidence_percentage']}%</p>
                <p><strong>Hyperplane Distance:</strong> {res['distance_to_hyperplane']}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="risk-low">
                <h3>✅ {res['label']}</h3>
                <p><strong>Risk Level:</strong> {res['risk_level']} | <strong>Confidence:</strong> {res['confidence_percentage']}%</p>
                <p><strong>Hyperplane Distance:</strong> {res['distance_to_hyperplane']}</p>
            </div>
            """, unsafe_allow_html=True)

        if res["risk_factors_detected"]:
            st.write("#### Clinical Risk Indicators Detected:")
            for rf in res["risk_factors_detected"]:
                st.warning(f"**{rf['factor']}:** {rf['detail']}")

# -------------------------------------------------------------
# MODULE 7: FEATURE IMPORTANCE ANALYSIS
# -------------------------------------------------------------
elif menu == "7. Feature Importance Analysis":
    st.markdown('<div class="main-header">Feature Significance & Statistical Ranking</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Pearson Correlation, ANOVA F-scores, and Mutual Information</div>', unsafe_allow_html=True)

    analysis = compute_feature_analysis(df_raw)
    
    st.info(analysis["feature_selection_summary"])
    
    feat_df = pd.DataFrame(analysis["features"])
    st.dataframe(feat_df[["name", "label", "target_correlation", "f_score", "mutual_info", "clinical_significance"]], use_container_width=True)

    st.subheader("Top Features by Correlation with Heart Disease")
    st.bar_chart(feat_df.set_index("label")["abs_correlation"].head(8))
