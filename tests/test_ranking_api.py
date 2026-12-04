import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_db
from app.db.database import Base
from app.main import app


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False)

    def override_get_db():
        with sessions() as session:
            yield session

    previous = app.dependency_overrides.get(get_db)
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = previous
        engine.dispose()


def test_rank_response_and_legacy_request(client):
    candidate = client.post("/candidates/", json={
        "name": "Demo", "skills": ["Python", "SQL"],
        "experience": 0, "preferred_role": "AI Engineer",
        "preferred_location": "Remote",
    })
    assert candidate.status_code == 201
    candidate_id = candidate.json()["id"]

    for remote_status in (True, None):
        response = client.post("/jobs/", json={
            "title": "AI Engineer", "description": "Build APIs",
            "skills": ["Python", "SQL"], "location": "Remote",
            "min_experience": 0, "company": None,
            "is_remote": remote_status,
        })
        assert response.status_code == 201

    filtered = client.post("/matches/rank", json={
        "candidate_id": candidate_id, "top_k": 5,
        "remote_only": True, "strict_location": " remote ",
    })
    assert filtered.status_code == 200
    body = filtered.json()
    assert body["total_eligible"] == 1
    assert body["returned"] == body["total"] == 1
    match = body["matches"][0]
    assert match["is_remote"] is True
    assert match["matched_skills"] == ["python", "sql"]
    assert match["final_score"] == 100.0
    assert set(match) >= {
        "job_id", "title", "company", "location", "is_remote",
        "matched_skills", "missing_skills", "skill_score", "role_score",
        "location_score", "final_score",
    }

    legacy = client.post("/matches/rank", json={
        "candidate_id": candidate_id, "top_k": 1,
    })
    assert legacy.status_code == 200
    assert legacy.json()["total_eligible"] == 2
    assert legacy.json()["returned"] == 1
    assert legacy.json()["matches"][0]["match_score"] == 100.0


@pytest.mark.parametrize("payload", [
    {"candidate_id": 0},
    {"candidate_id": 1, "top_k": 0},
    {"candidate_id": 1, "top_k": 101},
    {"candidate_id": 1, "strict_location": "   "},
    {"candidate_id": 1, "remote_only": "maybe"},
])
def test_invalid_rank_parameters_return_422(client, payload):
    assert client.post("/matches/rank", json=payload).status_code == 422


def test_unknown_candidate_returns_404(client):
    response = client.post("/matches/rank", json={"candidate_id": 99999})
    assert response.status_code == 404
    assert response.json()["detail"] == "Candidate not found"


def test_unified_recommendation_api(client, offline_embeddings):
    candidate = client.post("/candidates/", json={
        "name": "Demo", "skills": ["Python"], "experience": 0,
        "preferred_role": "Python Engineer", "preferred_location": "Remote",
    })
    assert candidate.status_code == 201
    job = client.post("/jobs/", json={
        "title": "Python Engineer", "description": "Build Python APIs",
        "skills": ["Python"], "location": "Remote",
        "min_experience": 0, "is_remote": True,
    })
    assert job.status_code == 201
    before = offline_embeddings.calls
    response = client.post("/matches/recommend", json={
        "candidate_id": candidate.json()["id"], "query": "Python APIs",
        "top_k": 1, "candidate_count": 1, "remote_only": True,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["query_used"] == "Python APIs"
    assert body["total_eligible"] == body["retrieved_count"] == body["returned_count"] == 1
    assert body["recommendations"][0]["job_id"] == job.json()["id"]
    assert body["recommendations"][0]["match_reason"]
    assert offline_embeddings.calls == before + 1

    empty = client.post("/matches/recommend", json={
        "candidate_id": candidate.json()["id"], "strict_location": "Mumbai",
    })
    assert empty.status_code == 200
    assert empty.json()["total_eligible"] == 0
    assert empty.json()["recommendations"] == []


@pytest.mark.parametrize("payload", [
    {"candidate_id": 1, "top_k": 0},
    {"candidate_id": 1, "top_k": 21},
    {"candidate_id": 1, "top_k": 2, "retrieval_k": 1},
    {"candidate_id": 1, "candidate_count": 2, "retrieval_k": 2},
    {"candidate_id": 1, "query": "  "},
    {"candidate_id": 1, "strict_location": "  "},
])
def test_invalid_recommendation_requests(client, payload):
    assert client.post("/matches/recommend", json=payload).status_code == 422


def test_recommendation_unknown_candidate(client):
    assert client.post("/matches/recommend", json={"candidate_id": 99999}).status_code == 404
