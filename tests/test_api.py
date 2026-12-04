from fastapi.testclient import TestClient

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.api.deps import get_db
from app.db.database import Base
from app.db.models import JobEmbedding
from app.config import get_settings


test_engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)

TestingSessionLocal = sessionmaker(
    bind=test_engine,
    expire_on_commit=False
)


def override_get_db():

    db = TestingSessionLocal()

    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def isolated_database_override():
    previous = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = override_get_db
    try:
        yield
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


def test_health():

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_create_job_and_match():

    Base.metadata.create_all(bind=test_engine)

    try:
        with TestClient(app) as client:

            job_response = client.post(
                "/jobs/",
                json={
                    "title": "Python Engineer",
                    "description": "Build Python APIs",
                    "skills": ["Python", "FastAPI"],
                    "location": "Remote",
                    "min_experience": 0,
                    "company": "Demo Co",
                    "is_remote": True
                }
            )

            assert job_response.status_code == 201
            assert job_response.json()["is_remote"] is True
            with TestingSessionLocal() as session:
                assert session.get(JobEmbedding, (
                    job_response.json()["id"], get_settings().embedding_model
                )) is not None

            candidate_response = client.post(
                "/candidates/",
                json={
                    "name": "Test Candidate",
                    "skills": ["Python", "FastAPI"],
                    "experience": 0,
                    "preferred_location": "Remote",
                    "preferred_role": "AI Engineer"
                }
            )

            assert candidate_response.status_code == 201
            assert candidate_response.json()["preferred_role"] == "AI Engineer"

            candidate_id = candidate_response.json()["id"]

            match_response = client.post(
                "/matches/rank",
                json={
                    "candidate_id": candidate_id,
                    "top_k": 5
                }
            )

            assert match_response.status_code == 200

            matches = match_response.json()["matches"]

            assert len(matches) == 1
            assert matches[0]["match_score"] == 100.0

    finally:
        Base.metadata.drop_all(bind=test_engine)
