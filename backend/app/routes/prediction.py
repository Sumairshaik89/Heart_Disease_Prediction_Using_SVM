from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from ..database import get_db
from ..schemas import (
    PatientInput, PredictionResponse, BatchPredictionRequest,
    BatchPredictionResponse, PredictionHistoryItem
)
from ..services.prediction_service import prediction_service

router = APIRouter(tags=["Predictions"])


@router.post("/predict", response_model=PredictionResponse, summary="Predict Heart Disease for a Single Patient")
def predict_heart_disease(patient: PatientInput, db: Session = Depends(get_db)):
    """
    Predicts heart disease risk using the trained SVM model.
    Applies data preprocessing, scaling, SVM classification, hyperplane distance calculation,
    and clinical risk factor analysis.
    """
    try:
        patient_dict = patient.model_dump()
        result = prediction_service.predict_and_log(patient_dict, db)
        return result
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model Inference Error: {str(e)}"
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Validation Error: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during prediction."
        )


@router.post("/predict/batch", response_model=BatchPredictionResponse, summary="Batch Prediction on Multiple Patients")
def batch_predict(batch_req: BatchPredictionRequest, db: Session = Depends(get_db)):
    """
    Executes SVM prediction on a collection of patient records.
    """
    try:
        patient_list = [p.model_dump() for p in batch_req.patients]
        results = prediction_service.predict_batch_and_log(patient_list, db)
        return {
            "total_processed": len(results),
            "predictions": results
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch processing error: {str(e)}"
        )


@router.get("/predictions/history", response_model=List[PredictionHistoryItem], summary="Get Prediction Log History")
def get_prediction_history(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    """
    Retrieves stored historical predictions from SQLite database for auditing and dashboard demonstration.
    """
    try:
        history = prediction_service.get_history(db, limit=limit, offset=offset)
        return history
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving prediction history: {str(e)}"
        )


@router.delete("/predictions/history", summary="Clear Prediction History")
def clear_prediction_history(db: Session = Depends(get_db)):
    """
    Clears demonstration prediction history from SQLite.
    """
    try:
        prediction_service.clear_history(db)
        return {"message": "Prediction history cleared successfully."}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error clearing prediction history: {str(e)}"
        )
