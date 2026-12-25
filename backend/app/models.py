import json
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text
from .database import Base

class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Patient metadata
    patient_name = Column(String(100), default="Anonymous Patient", nullable=True)

    # Patient inputs (JSON stringified)
    input_data = Column(Text, nullable=False)
    
    # Model predictions
    prediction = Column(Integer, nullable=False) # 0 or 1
    label = Column(String(100), nullable=False)
    risk_level = Column(String(50), nullable=False) # Low Risk, Moderate Risk, High Risk
    probability = Column(Float, nullable=True) # e.g. 0.8542
    confidence_percentage = Column(Float, nullable=True) # e.g. 85.42
    
    # SVM internal parameters
    distance_to_hyperplane = Column(Float, nullable=True)
    model_name = Column(String(100), default="Support Vector Machine (SVC)")
    kernel = Column(String(50), default="rbf")

    def to_dict(self):
        try:
            parsed_input = json.loads(self.input_data)
        except Exception:
            parsed_input = self.input_data

        return {
            "id": self.id,
            "patient_name": self.patient_name or "Anonymous Patient",
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "input_data": parsed_input,
            "prediction": self.prediction,
            "label": self.label,
            "risk_level": self.risk_level,
            "probability": self.probability,
            "confidence_percentage": self.confidence_percentage,
            "distance_to_hyperplane": self.distance_to_hyperplane,
            "model_name": self.model_name,
            "kernel": self.kernel
        }
