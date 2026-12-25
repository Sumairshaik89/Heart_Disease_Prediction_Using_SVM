import json
from datetime import datetime
from typing import Dict, Any, List
from sqlalchemy.orm import Session
from ..models import PredictionRecord
from ml.predict import predictor


class PredictionService:
    """Service to handle single and batch predictions, and prediction history persistence in SQLite."""

    def predict_and_log(self, patient_data: Dict[str, Any], db: Session) -> Dict[str, Any]:
        """Runs SVM inference on patient data and logs prediction record in database."""
        result = predictor.predict(patient_data)
        
        # Persist prediction in SQLite database
        patient_name = result.get("patient_name") or patient_data.get("patient_name") or "Anonymous Patient"
        record = PredictionRecord(
            patient_name=patient_name,
            timestamp=datetime.utcnow(),
            input_data=json.dumps(result["input_features"]),
            prediction=result["prediction"],
            label=result["label"],
            risk_level=result["risk_level"],
            probability=result["probability"],
            confidence_percentage=result["confidence_percentage"],
            distance_to_hyperplane=result["distance_to_hyperplane"],
            model_name=result["model_type"],
            kernel=result["kernel"]
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        
        # Attach generated ID and timestamp to response
        result["prediction_id"] = record.id
        result["patient_name"] = record.patient_name
        result["timestamp"] = record.timestamp.isoformat()
        
        return result

    def predict_batch_and_log(self, patient_list: List[Dict[str, Any]], db: Session) -> List[Dict[str, Any]]:
        """Processes a list of patient records."""
        results = []
        for patient in patient_list:
            res = self.predict_and_log(patient, db)
            results.append(res)
        return results

    def get_history(self, db: Session, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """Fetches stored historical predictions ordered by newest first."""
        records = db.query(PredictionRecord).order_by(PredictionRecord.timestamp.desc()).offset(offset).limit(limit).all()
        return [record.to_dict() for record in records]

    def clear_history(self, db: Session):
        """Clears test prediction history."""
        db.query(PredictionRecord).delete()
        db.commit()


prediction_service = PredictionService()
