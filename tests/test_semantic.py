from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_db
from app.db.database import Base
from app.db.models import Job, JobEmbedding
from app.main import app
from app.services import semantic
from scripts.backfill_embeddings import backfill


@pytest.fixture
def database(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    monkeypatch.setattr(semantic, "get_settings",
                        lambda: SimpleNamespace(embedding_model="fake-a"))
    yield sessions
    engine.dispose()


def add_job(session, title="Python Engineer", description="Python APIs", skills=None):
    job = Job(title=title, description=description, skills=skills or ["Python"],
              location="Remote", min_experience=0)
    session.add(job)
    session.flush()
    return job


def test_new_job_reused_then_regenerated(database, offline_embeddings):
    with database.begin() as session:
        job = add_job(session)
        original_id = job.id
        assert semantic.sync_job_embedding(session, job)
        session.flush()
        record = session.get(JobEmbedding, (job.id, "fake-a"))
        first_hash = record.content_hash
        first_time = record.updated_at
        assert record.dimensions == 3
        assert not semantic.sync_job_embedding(session, job)
        assert offline_embeddings.calls == 1
        job.description = "Changed Python APIs"
        assert semantic.sync_job_embedding(session, job)
        assert record.content_hash != first_hash
        assert record.updated_at >= first_time
        assert offline_embeddings.calls == 2
    with database() as session:
        assert session.get(Job, original_id).description == "Changed Python APIs"
        assert len(session.scalars(select(JobEmbedding)).all()) == 1


def test_backfill_twice_is_idempotent(database, offline_embeddings):
    with database.begin() as session:
        add_job(session, "Python Engineer")
        add_job(session, "SQL Analyst", "SQL reports", ["SQL"])
    assert backfill(database) == (2, 0)
    assert backfill(database) == (0, 2)
    assert offline_embeddings.calls == 2


def test_missing_and_stale_embeddings_are_not_silently_ignored(database):
    with database.begin() as session:
        first = add_job(session)
        second = add_job(session, "SQL Analyst", "SQL reports", ["SQL"])
    with database() as session:
        jobs = session.scalars(select(Job)).all()
        semantic.sync_job_embedding(session, first)
        session.commit()
        with pytest.raises(semantic.SemanticUnavailable, match="missing"):
            semantic.semantic_search("python", jobs, session)
        semantic.sync_job_embedding(session, second)
        session.commit()
        jobs[1].description = "Changed SQL reports"
        with pytest.raises(semantic.SemanticUnavailable, match="stale"):
            semantic.semantic_search("python", jobs, session)


def test_search_top_k_and_model_version_isolation(database):
    with database.begin() as session:
        add_job(session, "Python Engineer", "Python Python", ["Python"])
        add_job(session, "SQL Analyst", "SQL SQL", ["SQL"])
    with database() as session:
        jobs = session.scalars(select(Job)).all()
        for job in jobs:
            semantic.sync_job_embedding(session, job, "fake-a")
        session.commit()
        result = semantic.semantic_search("python", jobs, session, top_k=1)
        assert len(result) == 1
        assert result[0]["job_id"] == jobs[0].id
        assert -1 <= result[0]["similarity_score"] <= 1
        semantic.get_settings = lambda: SimpleNamespace(embedding_model="fake-b")
        with pytest.raises(semantic.SemanticUnavailable, match="missing"):
            semantic.semantic_search("python", jobs, session)
        for job in jobs:
            semantic.sync_job_embedding(session, job, "fake-b")
        session.commit()
        assert len(semantic.semantic_search("python", jobs, session)) == 2
        assert len(session.scalars(select(JobEmbedding)).all()) == 4


def test_bad_vector_dimensions_and_model_failure(database, monkeypatch):
    with database.begin() as session:
        job = add_job(session)
        semantic.sync_job_embedding(session, job)
    with database() as session:
        job = session.scalar(select(Job))
        record = session.get(JobEmbedding, (job.id, "fake-a"))
        record.dimensions = 4
        session.commit()
        with pytest.raises(semantic.SemanticUnavailable, match="dimensions"):
            semantic.semantic_search("python", [job], session)
        record.dimensions = 3
        session.commit()
        monkeypatch.setattr(semantic, "load_embedding_model",
                            lambda name: (_ for _ in ()).throw(RuntimeError("offline")))
        with pytest.raises(semantic.SemanticUnavailable, match="model unavailable"):
            semantic.semantic_search("python", [job], session)


def test_job_create_rolls_back_when_model_fails(database, monkeypatch):
    def override_db():
        with database() as session:
            yield session
    previous = app.dependency_overrides.get(get_db)
    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr(semantic, "load_embedding_model",
                        lambda name: (_ for _ in ()).throw(RuntimeError("offline")))
    try:
        with TestClient(app) as client:
            response = client.post("/jobs/", json={
                "title": "New job", "description": "New description",
                "skills": ["Python"], "location": "Remote", "min_experience": 0,
            })
            assert response.status_code == 503
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = previous
    with database() as session:
        assert session.scalar(select(Job)) is None


def test_semantic_api_validates_empty_query_and_top_k(database):
    with TestClient(app) as client:
        assert client.post("/matches/semantic", json={"query": "   "}).status_code == 422
        assert client.post("/matches/semantic", json={"query": "python", "top_k": 0}).status_code == 422
