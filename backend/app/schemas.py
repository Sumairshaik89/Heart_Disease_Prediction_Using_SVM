from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict, Any


class PatientInput(BaseModel):
    """
    Standardized patient clinical parameters for Heart Disease SVM inference.
    Supports both standard dataset field names and user-friendly aliases.
    """
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 58,
                "sex": 1,
                "cp": 2,
                "trestbps": 140,
                "chol": 250,
                "fbs": 0,
                "restecg": 1,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 1.6,
                "slope": 1,
                "ca": 0,
                "thal": 2
            }
        }
    )

    patient_name: Optional[str] = Field("Anonymous Patient", description="Full name or identifier of the patient", max_length=100)
    age: float = Field(..., ge=18, le=120, description="Patient age in years")
    sex: int = Field(..., ge=0, le=1, description="0 = Female, 1 = Male")
    cp: int = Field(..., ge=0, le=3, description="Chest Pain Type (0: Typical Angina, 1: Atypical Angina, 2: Non-anginal, 3: Asymptomatic)")
    trestbps: float = Field(..., ge=60, le=260, description="Resting blood pressure in mm Hg on admission")
    chol: float = Field(..., ge=80, le=650, description="Serum cholesterol in mg/dl")
    fbs: int = Field(0, ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)")
    restecg: int = Field(0, ge=0, le=2, description="Resting electrocardiographic results (0: normal, 1: ST-T wave abnormality, 2: LV hypertrophy)")
    thalach: float = Field(..., ge=50, le=240, description="Maximum heart rate achieved during exercise stress test")
    exang: int = Field(0, ge=0, le=1, description="Exercise induced angina (1 = yes, 0 = no)")
    oldpeak: float = Field(0.0, ge=0.0, le=10.0, description="ST depression induced by exercise relative to rest")
    slope: int = Field(1, ge=0, le=2, description="Slope of peak exercise ST segment (0: upsloping, 1: flat, 2: downsloping)")
    ca: int = Field(0, ge=0, le=3, description="Number of major vessels (0-3) colored by fluoroscopy")
    thal: int = Field(2, ge=1, le=3, description="Thallium stress scan (1: normal, 2: fixed defect, 3: reversible defect)")


class RiskFactorItem(BaseModel):
    factor: str
    detail: str


class PredictionResponse(BaseModel):
    prediction_id: Optional[int] = None
    patient_name: Optional[str] = "Anonymous Patient"
    prediction: int = Field(..., description="0 = No Disease / Low Risk, 1 = Disease Present / High Risk")
    label: str = Field(..., description="Human-readable prediction label")
    risk_level: str = Field(..., description="Low Risk, Moderate Risk, or High Risk")
    status_color: str = Field(..., description="success, warning, or danger")
    probability: Optional[float] = Field(None, description="Calibrated posterior probability of heart disease [0.0 - 1.0]")
    confidence_percentage: Optional[float] = Field(None, description="Model prediction confidence score in percent")
    distance_to_hyperplane: Optional[float] = Field(None, description="Signed perpendicular distance from the SVM separating hyperplane")
    model_type: str = "Support Vector Machine (SVC)"
    kernel: str = "rbf"
    input_features: Dict[str, float]
    risk_factors_detected: List[RiskFactorItem] = []
    summary_message: str
    timestamp: Optional[str] = None


class BatchPredictionRequest(BaseModel):
    patients: List[PatientInput]


class BatchPredictionResponse(BaseModel):
    total_processed: int
    predictions: List[PredictionResponse]


class PredictionHistoryItem(BaseModel):
    id: int
    patient_name: Optional[str] = "Anonymous Patient"
    timestamp: Optional[str] = None
    input_data: Dict[str, Any]
    prediction: int
    label: str
    risk_level: str
    probability: Optional[float] = None
    confidence_percentage: Optional[float] = None
    distance_to_hyperplane: Optional[float] = None
    model_name: str
    kernel: str


class ModelMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1_score: float
    roc_auc: Optional[float] = None
    train_accuracy: Optional[float] = None
    cv_score_mean: Optional[float] = None
    cv_score_std: Optional[float] = None


class ModelInfoResponse(BaseModel):
    model_name: str
    is_trained: bool
    kernel: str
    hyperparameters: Dict[str, Any]
    metrics: Optional[ModelMetrics] = None
    features_count: int
    features_list: List[str]
    feature_metadata: Optional[Dict[str, Any]] = None
    last_trained: Optional[str] = None


class DatasetInfoResponse(BaseModel):
    total_records: int
    total_features: int
    target_distribution: Dict[str, int]
    missing_values_count: int
    numerical_features: List[str]
    categorical_features: List[str]
    summary_statistics: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    database_connected: bool
    timestamp: str
