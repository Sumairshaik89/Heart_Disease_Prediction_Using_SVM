from datetime import datetime
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from ..config import settings
from ..database import get_db
from ..schemas import HealthResponse
from ml.predict import predictor

router = APIRouter(tags=["Health & Status"])


@router.get("/health", response_model=HealthResponse, summary="System Health & Diagnostic Check")
def check_health(db: Session = Depends(get_db)):
    """
    Checks operational status of the FastAPI backend, ML model loader, and database connectivity.
    """
    # Check DB
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
        
    model_ok = predictor.is_loaded
    status = "healthy" if (db_ok and model_ok) else "degraded" if db_ok else "unhealthy"

    return {
        "status": status,
        "version": settings.PROJECT_VERSION,
        "model_loaded": model_ok,
        "database_connected": db_ok,
        "timestamp": datetime.utcnow().isoformat()
    }
