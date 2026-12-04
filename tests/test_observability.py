import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import app
from app.observability import request_metrics, timed_stage


def test_request_log_has_safe_structured_fields(caplog):
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = TestClient(app).get("/health")
    assert response.status_code == 200
    records = [json.loads(record.message) for record in caplog.records
               if record.message.startswith('{"event":"api_request"')]
    assert records
    entry = records[-1]
    assert entry["request_id"] == response.headers["X-Request-ID"]
    assert entry["endpoint"] == "/health"
    assert entry["status"] == 200
    assert entry["duration_ms"] >= 0
    assert isinstance(entry["stage_ms"], dict)
    assert "authorization" not in caplog.text.casefold()


def test_log_does_not_include_request_body(caplog):
    marker = "PRIVATE_CANDIDATE_MESSAGE_MARKER"
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = TestClient(app).post("/agent/chat", json={
            "candidate_id": 999999, "session_id": None, "message": marker})
    assert response.status_code == 404
    assert marker not in caplog.text


def test_stage_durations_are_collected_without_payloads(caplog):
    demo = FastAPI()
    demo.middleware("http")(request_metrics)

    @demo.get("/measured")
    def measured():
        with timed_stage("embedding_retrieval"):
            return {"ok": True}

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = TestClient(demo).get("/measured")
    entry = next(json.loads(record.message) for record in caplog.records
                 if record.message.startswith('{"event":"api_request"'))
    assert response.status_code == 200
    assert entry["endpoint"] == "/measured"
    assert entry["stage_ms"]["embedding_retrieval"] >= 0
