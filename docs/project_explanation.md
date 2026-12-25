# Academic Project Explanation: Heart Disease Prediction using SVM

## 1. What is Support Vector Machine (SVM)?
Support Vector Machine (SVM) is a powerful supervised machine learning algorithm primarily used for linear and non-linear binary and multi-class classification. SVM works by mapping input data points into an $n$-dimensional feature space and constructing an optimal geometric boundary called a **hyperplane** that separates different classes with the maximum possible margin.

---

## 2. Why is SVM Used for Heart Disease Prediction?
Cardiovascular disease detection involves complex physiological interactions among clinical variables (such as blood pressure, ST-segment depression, cholesterol, and nuclear scan perfusion).
- **High-Dimensional Effectiveness:** SVM excels in multidimensional datasets where features have non-linear correlations.
- **Resistance to Overfitting:** By maximizing the margin rather than minimizing training error alone, SVM generalizes exceptionally well to unseen test data.
- **Global Optimality:** SVM optimization is framed as a convex quadratic programming problem with a unique global minimum, avoiding local optima issues common in deep neural networks.
- **Kernel Trick Capability:** It transforms linearly inseparable clinical features into higher dimensions where separation is straightforward.

---

## 3. What is Data Preprocessing?
Data preprocessing is the systematic preparation of raw clinical data before feeding it into machine learning models. It involves:
1. **Handling Missing Values:** Replacing missing clinical measurements using median imputation for continuous variables and mode imputation for categorical parameters.
2. **Duplicate Removal:** Eliminating redundant rows to prevent training bias.
3. **Invalid Value Verification:** Ensuring clinical parameters fall within physically possible bounds (e.g., blood pressure between 80 and 240 mm Hg).
4. **Encoding Categorical Features:** Formatting categorical indicators (e.g., sex, chest pain type, resting ECG) into machine-readable numeric formats.

---

## 4. Why is Feature Scaling Crucial for SVM?
SVM algorithms compute Euclidean distances between feature vectors ($||x_i - x_j||$) to find support vectors and calculate margin boundaries.
- If features have vastly different numerical ranges (e.g., `chol` ranges from 120 to 560 mg/dl while `oldpeak` ranges from 0.0 to 6.0 mm), the feature with the larger numerical magnitude will dominate the distance computation.
- Applying **StandardScaler** transforms every numerical feature to have a mean of $\mu = 0$ and standard deviation of $\sigma = 1$:
  $$z = \frac{x - \mu}{\sigma}$$
- **Crucial Rule:** The scaler must be fitted **only on training data** and applied to test and inference data to strictly prevent data leakage.

---

## 5. What is Feature Selection?
Feature selection is the process of identifying the most informative physiological attributes that correlate with the target outcome while eliminating redundant or noisy attributes.
In this project:
- Pearson correlation matrix assesses linear relationship with cardiovascular disease.
- ANOVA F-test (`SelectKBest` with `f_classif`) and Mutual Information rank the predictive strength of each attribute.
- All 13 verified attributes are retained based on clinical relevance to maximize diagnostic specificity.

---

## 6. What is Train/Test Split?
A train/test split divides the dataset into two disjoint sets:
- **Training Set (80%):** Used by the SVM algorithm to learn hyperplane coefficients and find support vectors.
- **Testing Set (20%):** Kept completely isolated during training. It evaluates how well the trained model generalizes to new, unseen patients.
- **Stratification:** Splitting is stratified to ensure the ratio of healthy vs. heart disease patients remains identical in both training and testing partitions.

---

## 7. What is a Hyperplane?
A hyperplane is a decision boundary that divides the feature space into two regions, one for each class:
$$w \cdot x + b = 0$$
Where:
- $w$ is the normal weight vector perpendicular to the hyperplane.
- $x$ is the patient feature vector.
- $b$ is the bias term determining the offset from the origin.

For a 2D feature space, the hyperplane is a line; for a 3D feature space, it is a 2D plane; and for a 13-dimensional space (as in this project), it is a 12-dimensional hyperplane.

---

## 8. What is the Margin in SVM?
The margin is the geometric distance between the separating hyperplane and the closest data points of either class.
- The distance between the positive margin hyperplane ($w \cdot x + b = +1$) and the negative margin hyperplane ($w \cdot x + b = -1$) is:
  $$\text{Margin} = \frac{2}{\|w\|}$$
- SVM solves an optimization problem to **maximize** this margin ($ \min \frac{1}{2} \|w\|^2 $) while penalizing misclassifications.

---

## 9. What are Support Vectors?
Support vectors are the critical data points that lie directly on or inside the margin boundaries.
- They are the most informative and difficult-to-classify samples.
- The position and orientation of the optimal hyperplane depend **exclusively** on support vectors.
- If any other patient data point in the training set is moved or removed (as long as it does not cross the margin), the hyperplane remains completely unchanged.

---

## 10. What is the Kernel Trick?
When patient data cannot be separated linearly in the original 13-dimensional space, the kernel trick implicitly maps the input vectors into a higher-dimensional Hilbert space $\Phi(x)$ without explicitly calculating high-dimensional coordinates.
- **Radial Basis Function (RBF) Kernel:**
  $$K(x, x') = \exp(-\gamma \|x - x'\|^2)$$
- The RBF kernel computes similarity based on Euclidean distance and allows the model to form complex, curved decision surfaces.

---

## 11. What is a Confusion Matrix?
A confusion matrix is a 2x2 contingency table that summarizes classification outcomes:

| | Predicted Negative (Healthy) | Predicted Positive (Disease) |
|---|---|---|
| **Actual Negative (0)** | **True Negative (TN)** | **False Positive (FP - Type I Error)** |
| **Actual Positive (1)** | **False Negative (FN - Type II Error)** | **True Positive (TP)** |

In cardiovascular screening, **False Negatives (FN)** are the most critical metric to minimize because missing a patient with coronary disease can have life-threatening consequences.

---

## 12. Explanation of Academic Evaluation Metrics
1. **Accuracy:** Overall proportion of correct predictions:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
2. **Precision (Positive Predictive Value):** Of all patients flagged with heart disease, how many actually had it:
   $$\text{Precision} = \frac{TP}{TP + FP}$$
3. **Recall / Sensitivity (True Positive Rate):** Of all patients who truly have heart disease, how many did the SVM detect:
   $$\text{Recall} = \frac{TP}{TP + FN}$$
4. **Specificity (True Negative Rate):** Of all healthy individuals, how many were correctly identified as healthy:
   $$\text{Specificity} = \frac{TN}{TN + FP}$$
5. **F1-Score:** The harmonic mean of precision and recall:
   $$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
6. **ROC AUC Score:** Area under the Receiver Operating Characteristic curve plotting Sensitivity (TPR) vs. False Positive Rate ($1 - \text{Specificity}$) across all probability thresholds.

---

## 13. End-to-End Prediction Flow for a New Patient
1. **Input Submission:** User enters patient parameters (Age, BP, Cholesterol, Chest Pain, ECG, Max HR, Oldpeak, Thal) in React UI.
2. **REST API Transmission:** React sends JSON payload via Axios POST to FastAPI `/api/predict`.
3. **Validation:** Pydantic schema validates range boundaries and data types.
4. **Feature Normalization:** Pipeline transforms numerical fields using the fitted `StandardScaler` parameters ($\mu, \sigma$) saved in `scaler.joblib`.
5. **SVM Inference:** Trained SVC model computes dot product with support vectors and calculates distance to hyperplane.
6. **Probability Calibration:** Platt scaling converts decision distance to a calibrated posterior probability score.
7. **Risk Analysis:** Engine checks elevated indicators (Hypertension, ST depression, high cholesterol, etc.) and tags risk factors.
8. **Persistence:** Request and result are logged into the SQLite database.
9. **UI Display:** React renders prediction category, certainty gauge, hyperplane margin distance, and identified risk factors.
