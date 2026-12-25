# Heart Disease Prediction using SVM — Academic Viva Voce Questions & Answers

This document contains 35 frequently asked viva voce questions and detailed answers prepared for a college project examination.

---

### Q1: What is the primary objective of this project?
**Answer:** The objective is to design, implement, evaluate, and deploy an academic-grade machine learning system that uses Support Vector Machines (SVM) to predict coronary heart disease risk from clinical and diagnostic observations, delivered via a production-style FastAPI backend and React frontend.

---

### Q2: Why did you choose Support Vector Machine (SVM) over Logistic Regression or Decision Trees?
**Answer:** SVM is well-suited for cardiovascular prediction because:
1. It maximizes the margin between classes, yielding superior generalization on unseen medical records.
2. The RBF kernel effectively models non-linear interactions among clinical variables.
3. It relies only on support vectors on the boundary, making it robust against outliers far from the decision threshold.
4. Convex quadratic optimization ensures a global minimum without getting trapped in local optima.

---

### Q3: What dataset was used and what are its key features?
**Answer:** The canonical Cleveland Heart Disease Dataset from the UCI Machine Learning Repository. It contains 303 patient records with 13 clinically relevant attributes:
1. `age`: Age in years
2. `sex`: Biological sex (1 = male, 0 = female)
3. `cp`: Chest pain type (0: typical angina, 1: atypical angina, 2: non-anginal, 3: asymptomatic)
4. `trestbps`: Resting blood pressure (mm Hg)
5. `chol`: Serum cholesterol (mg/dl)
6. `fbs`: Fasting blood sugar > 120 mg/dl
7. `restecg`: Resting ECG results (normal, ST-T abnormality, LVH)
8. `thalach`: Maximum heart rate achieved during stress test
9. `exang`: Exercise-induced angina (1 = yes, 0 = no)
10. `oldpeak`: ST depression induced by exercise relative to rest
11. `slope`: Slope of peak exercise ST segment (upsloping, flat, downsloping)
12. `ca`: Major vessels colored by fluoroscopy (0–3)
13. `thal`: Thallium nuclear scan (normal, fixed defect, reversible defect)

---

### Q4: What is data leakage and how did you prevent it?
**Answer:** Data leakage occurs when information from the test dataset is inadvertently used to train the model or fit preprocessing transformations. We prevented it by:
1. Performing the train/test split **first**.
2. Fitting the `StandardScaler` **exclusively on the training partition** (`X_train`).
3. Using the pre-fitted scaler parameters to transform `X_test` and live inference inputs without re-fitting.

---

### Q5: What is a hyperplane in SVM?
**Answer:** A hyperplane is an $(n-1)$-dimensional affine subspace that linearly separates two classes in an $n$-dimensional space. Its equation is:
$$w \cdot x + b = 0$$
Where $w$ is the normal weight vector and $b$ is the scalar bias.

---

### Q6: What are support vectors and why are they important?
**Answer:** Support vectors are the data points closest to the separating hyperplane lying on the margins $w \cdot x + b = \pm 1$. They are critical because the optimal hyperplane is determined solely by these points. If all other training points are deleted, the decision boundary remains unchanged.

---

### Q7: What is the geometric margin and how is it calculated?
**Answer:** The geometric margin is the Euclidean distance between the positive margin hyperplane ($w \cdot x + b = +1$) and negative margin hyperplane ($w \cdot x + b = -1$). It is calculated as:
$$\text{Margin} = \frac{2}{\|w\|}$$

---

### Q8: What optimization problem does SVM solve during training?
**Answer:** SVM solves a convex quadratic optimization problem:
$$\min_{w, b, \xi} \frac{1}{2} \|w\|^2 + C \sum_{i=1}^{N} \xi_i$$
Subject to the constraint:
$$y_i (w \cdot \Phi(x_i) + b) \ge 1 - \xi_i, \quad \xi_i \ge 0$$
Where $\xi_i$ are slack variables allowing soft-margin classification and $C$ is the regularization parameter.

---

### Q9: What is the role of the regularization hyperparameter $C$?
**Answer:** $C$ controls the trade-off between maximizing the margin width and minimizing classification errors:
- **Small $C$:** Prioritizes a wider margin, allowing more training points inside the margin or misclassified (higher bias, lower variance).
- **Large $C$:** Strictly penalizes misclassification, creating a narrower margin (lower bias, risk of overfitting).

---

### Q10: What is the Kernel Trick and why is it useful?
**Answer:** The Kernel Trick computes the inner product $\langle \Phi(x), \Phi(x') \rangle$ between data points in a high-dimensional feature space using a kernel function $K(x, x')$ directly in the original space without ever explicitly computing the high-dimensional coordinates $\Phi(x)$. This eliminates computational overhead while enabling non-linear decision boundaries.

---

### Q11: What is the Radial Basis Function (RBF) kernel formula?
**Answer:**
$$K(x, x') = \exp(-\gamma \|x - x'\|^2)$$
Where $\gamma = \frac{1}{2\sigma^2}$ defines how far the influence of a single training point reaches.

---

### Q12: What does the hyperparameter $\gamma$ (gamma) control in RBF SVM?
**Answer:**
- **Low $\gamma$:** Large variance $\sigma^2$; Gaussian bell has a wide radius; points far away influence each other; smoother boundary.
- **High $\gamma$:** Small variance; Gaussian bell has a narrow radius; each point has localized influence; can lead to overfitting with complex "island" boundaries.

---

### Q13: Why is feature scaling mandatory for SVM?
**Answer:** SVM computes geometric distances $\|x_i - x_j\|$. Without scaling, a feature with large values (like cholesterol at 300) would dominate a feature with small values (like ST depression at 1.2), distorting the distance metric and rendering the margin meaningless.

---

### Q14: What scaler was used and why?
**Answer:** `StandardScaler` from scikit-learn. It standardizes features by removing the mean ($\mu = 0$) and scaling to unit variance ($\sigma = 1$), ensuring equal geometric weighting across all 13 features.

---

### Q15: How did you tune the hyperparameters for the SVM model?
**Answer:** Using `GridSearchCV` with 5-fold Stratified Cross-Validation (`StratifiedKFold`). We evaluated combinations of:
- Kernels: `linear`, `rbf`
- $C$: `[0.1, 1.0, 5.0, 10.0, 50.0]`
- $\gamma$: `['scale', 'auto', 0.01, 0.05, 0.1]`
The best hyperparameter combination was selected based on the highest cross-validation F1-score.

---

### Q16: What is a Confusion Matrix and what are its four components?
**Answer:**
1. **True Positive (TP):** Patient has heart disease and model correctly predicted disease.
2. **True Negative (TN):** Patient is healthy and model correctly predicted healthy.
3. **False Positive (FP):** Patient is healthy but model incorrectly predicted disease (Type I error).
4. **False Negative (FN):** Patient has heart disease but model missed it (Type II error).

---

### Q17: Which error is more dangerous in medical diagnosis: False Positive or False Negative?
**Answer:** **False Negative (FN)** is significantly more dangerous. Missing a patient with coronary heart disease denies them life-saving treatment. A False Positive results in follow-up confirmatory tests, whereas a False Negative can result in cardiac arrest or mortality.

---

### Q18: What is the difference between Precision and Recall?
**Answer:**
- **Precision:** $\frac{TP}{TP + FP}$ — Out of all patients predicted to have heart disease, what percentage actually have it?
- **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ — Out of all patients who genuinely have heart disease, what percentage did the model detect?

---

### Q19: What is Specificity?
**Answer:** Specificity (True Negative Rate) measures the proportion of actual negative (healthy) cases correctly identified:
$$\text{Specificity} = \frac{TN}{TN + FP}$$

---

### Q20: What is the F1-score and why is it preferred over raw Accuracy?
**Answer:** F1-score is the harmonic mean of Precision and Recall:
$$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
Accuracy can be misleading on imbalanced datasets (e.g., predicting the majority class always gives high accuracy). F1-score penalizes models that sacrifice recall for precision or vice-versa.

---

### Q21: What is the ROC Curve and ROC-AUC?
**Answer:**
- **ROC Curve:** Plots True Positive Rate (Sensitivity) vs. False Positive Rate ($1 - \text{Specificity}$) across all discrimination thresholds from 0 to 1.
- **ROC-AUC:** The Area Under the ROC Curve. A score of 1.0 represents a perfect classifier; 0.5 represents random guessing. Our model achieves a high AUC demonstrating strong discrimination capability.

---

### Q22: How does SVM output a probability score if it is inherently a non-probabilistic margin classifier?
**Answer:** Standard SVM outputs an uncalibrated signed distance to the hyperplane ($w \cdot x + b$). By enabling `probability=True` in scikit-learn, **Platt Scaling** fits a logistic regression model over the SVM decision scores using 5-fold cross-validation during training to produce calibrated posterior probabilities $P(y=1|x)$.

---

### Q23: What happens when a new patient record is submitted via the React frontend?
**Answer:**
1. React collects 13 fields and sends an HTTP POST request with JSON to `/api/predict`.
2. FastAPI validates the payload with Pydantic.
3. The preprocessing service transforms numeric fields with the saved `StandardScaler`.
4. The trained SVC model calculates the hyperplane distance and probability.
5. Risk factor rules identify specific physiological elevations.
6. The request and result are saved in the SQLite database.
7. A JSON response is returned and rendered in React.

---

### Q24: What database is used and how is it structured?
**Answer:** SQLite is used via SQLAlchemy ORM. The `predictions` table stores:
- `id` (Primary Key)
- `timestamp` (DateTime)
- `input_data` (JSON text of the 13 clinical features)
- `prediction` (0 or 1)
- `label`, `risk_level`, `probability`, `confidence_percentage`
- `distance_to_hyperplane`, `model_name`, `kernel`

---

### Q25: Why did you choose FastAPI over Flask or Django?
**Answer:**
1. **Automatic OpenAPI/Swagger Documentation:** Interactive API testing at `/docs`.
2. **Pydantic Validation:** Strict runtime data type and range validation.
3. **High Performance:** Built on Starlette and ASGI for asynchronous concurrency.
4. **Clean Architecture:** Modular router separation.

---

### Q26: What is the purpose of the Streamlit application in this project?
**Answer:** Streamlit serves as an **ML Experimentation & Analytics Laboratory**. While the React app provides a clean clinical workflow, Streamlit allows ML researchers to:
- Dynamically upload custom datasets
- Adjust SVM kernel, $C$, and $\gamma$ on the fly
- Compare linear vs. non-linear decision boundaries
- Download evaluation metrics in JSON format

---

### Q27: What are the top 3 most predictive clinical features identified in your analysis?
**Answer:**
1. **Thallium Stress Scan (`thal`):** Reflects reversible myocardial ischemia or fixed necrosis.
2. **Chest Pain Type (`cp`):** Differentiates typical angina from non-cardiac pain.
3. **Number of Major Vessels Colored (`ca`):** Directly indicates fluoroscopic coronary stenosis.

---

### Q28: What is ST depression (`oldpeak`) and why is it clinically significant?
**Answer:** ST depression measures the displacement of the ST segment below the isoelectric baseline on an ECG during exercise. Exercise-induced ST depression $\ge 1.5$ mm is a classic hallmark of subendocardial myocardial ischemia.

---

### Q29: What is the difference between a Linear SVM and an RBF SVM?
**Answer:**
- **Linear SVM:** Creates a flat hyperplane in the original feature space. Fast to compute with fewer hyperparameters ($C$ only), but cannot separate non-linearly distributed classes.
- **RBF SVM:** Creates complex curved decision surfaces by mapping into infinite-dimensional space using distance-based Gaussian functions.

---

### Q30: How does the system handle missing or invalid patient data?
**Answer:**
- Missing numerical values are imputed using median values derived from the training distribution.
- Categorical features use mode imputation.
- Pydantic models validate that clinical fields fall within physiological limits (e.g., age 18–120, blood pressure 60–260 mm Hg) and reject invalid inputs with HTTP 422.

---

### Q31: How is clinical decision support presented to practitioners in your application?
**Answer:** The system computes the signed distance to the SVM separating hyperplane, calibrates risk probability via Platt scaling, categorizes the risk profile into tiered levels (Low, Moderate, High), and extracts explicit physiological risk indicators for clinical transparency.

---

### Q32: What are the primary limitations of the current system?
**Answer:**
1. **Dataset Sample Size:** 303 patient records from a single medical center (Cleveland Clinic).
2. **Demographic Diversity:** Limited representation across different geographic and ethnic populations.
3. **Static Model:** Model does not continually train online with new streaming patient records.

---

### Q33: How could this project be improved in future work?
**Answer:**
1. Multi-center dataset federation (combining Hungarian, Long Beach, and Swiss datasets).
2. Integration with Electronic Health Record (EHR) systems via HL7/FHIR standards.
3. Implementation of SHAP (SHapley Additive exPlanations) for local patient-level feature explainability.
4. Deployment on cloud Kubernetes with automated CI/CD model retraining.

---

### Q34: What is the time complexity of SVM during training and inference?
**Answer:**
- **Training:** $O(N^2 \cdot D)$ to $O(N^3 \cdot D)$ depending on the kernel and $C$, where $N$ is sample size and $D$ is feature dimensions.
- **Inference:** $O(N_{sv} \cdot D)$, where $N_{sv}$ is the number of support vectors (very fast, practically instantaneous for a single patient).

---

### Q35: How is this monorepo deployed and containerized?
**Answer:** Using `docker-compose.yml` with three microservices:
1. `backend`: FastAPI running on port 8000
2. `frontend`: React/Vite web server on port 5173
3. `streamlit`: Streamlit analytics server on port 8501
All services communicate over an internal Docker network with persistent volumes for model weights and SQLite data.
