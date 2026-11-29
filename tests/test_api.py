from app.main import app
from fastapi.testclient import TestClient
import pytest

import json
import logging
import app.main as api

client = TestClient(app)

def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(api, "model", object())

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_endpoint_reports_model_not_ready(monkeypatch, caplog):
    monkeypatch.setattr(api, "model", None)

    with caplog.at_level(logging.WARNING, logger="mp034_api"):
        response = client.get("/health")

    assert response.status_code == 503

    log_records = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "mp034_api"
    ]
    assert any(
        record.get("event") == "readiness_failure"
        for record in log_records
    )



def test_predict_endpoint_valid():
    payload = {
        "panel_area_m2": 30.0,
        "sunshine_hours": 6.0,
        "temp_c": 30.0,
        "dust_days": 10.0,
        "panel_age_yr": 3.0,
        "cloud_cover_pct": 20.0,
        "roof_type": "flat",
        "area": "New Colony",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], float)


def test_predict_endpoint_invalid_temp():
    # Rule: temp_c above 75 must be rejected with 422
    payload = {
        "panel_area_m2": 30.0,
        "sunshine_hours": 6.0,
        "temp_c": 80.0,  # Invalid: > 75
        "dust_days": 10.0,
        "panel_age_yr": 3.0,
        "cloud_cover_pct": 20.0,
        "roof_type": "flat",
        "area": "New Colony",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_endpoint_invalid_age():
    # Rule: panel_age_yr below 0 must be rejected with 422
    payload = {
        "panel_area_m2": 30.0,
        "sunshine_hours": 6.0,
        "temp_c": 30.0,
        "dust_days": 10.0,
        "panel_age_yr": -1.0,  # Invalid: < 0
        "cloud_cover_pct": 20.0,
        "roof_type": "flat",
        "area": "New Colony",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
