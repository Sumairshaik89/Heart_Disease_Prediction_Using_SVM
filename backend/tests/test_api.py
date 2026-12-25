import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert "version" in data
    assert "model_loaded" in data


def test_model_info_endpoint():
    response = client.get("/api/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert data["features_count"] == 13


def test_dataset_info_endpoint():
    response = client.get("/api/dataset/info")
    assert response.status_code == 200
    data = response.json()
    assert data["total_records"] > 0
    assert data["total_features"] == 13
    assert "target_distribution" in data


def test_features_metadata_endpoint():
    response = client.get("/api/features")
    assert response.status_code == 200
    data = response.json()
    assert len(data["features"]) == 13
    assert "metadata" in data


def test_prediction_valid_input():
    payload = {
        "patient_name": "Eleanor Vance",
        "age": 55,
        "sex": 1,
        "cp": 2,
        "trestbps": 130,
        "chol": 240,
        "fbs": 0,
        "restecg": 0,
        "thalach": 160,
        "exang": 0,
        "oldpeak": 0.5,
        "slope": 0,
        "ca": 0,
        "thal": 2
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in [0, 1]
    assert data["patient_name"] == "Eleanor Vance"
    assert data["model_type"] == "Support Vector Machine (SVC)"
    assert "prediction_id" in data


def test_prediction_invalid_input_validation():
    # Negative age & out-of-range blood pressure
    invalid_payload = {
        "age": -10,
        "sex": 1,
        "cp": 0,
        "trestbps": 999,
        "chol": 200,
        "thalach": 140
    }
    response = client.post("/api/predict", json=invalid_payload)
    assert response.status_code == 422 # Pydantic Validation Error


def test_batch_prediction():
    payload = {
        "patients": [
            {
                "age": 45, "sex": 0, "cp": 1, "trestbps": 120, "chol": 210,
                "fbs": 0, "restecg": 0, "thalach": 170, "exang": 0,
                "oldpeak": 0.0, "slope": 0, "ca": 0, "thal": 1
            },
            {
                "age": 68, "sex": 1, "cp": 0, "trestbps": 160, "chol": 290,
                "fbs": 1, "restecg": 2, "thalach": 110, "exang": 1,
                "oldpeak": 3.4, "slope": 2, "ca": 3, "thal": 3
            }
        ]
    }
    response = client.post("/api/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_processed"] == 2
    assert len(data["predictions"]) == 2


def test_prediction_history():
    response = client.get("/api/predictions/history")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
