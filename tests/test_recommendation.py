from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import Candidate, Job
from app.services import semantic
from app.services.recommendation import recommend


@pytest.fixture
def db(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    monkeypatch.setattr(semantic, "get_settings",
                        lambda: SimpleNamespace(embedding_model="fake-a"))
    yield sessions
    engine.dispose()


def setup(db, specs, *, skills=None, role=None, location=None, experience=0):
    with db.begin() as session:
        candidate = Candidate(name="Demo", skills=skills if skills is not None else ["Python"],
                              experience=experience, preferred_role=role,
                              preferred_location=location)
        session.add(candidate)
        jobs = []
        for title, description, required, minimum, remote, city in specs:
            job = Job(title=title, description=description, skills=required,
                      min_experience=minimum, is_remote=remote, location=city)
            session.add(job)
            jobs.append(job)
        session.flush()
        for job in jobs:
            semantic.sync_job_embedding(session, job)
    return candidate.id


def run(db, candidate_id, **kwargs):
    with db() as session:
        candidate = session.get(Candidate, candidate_id)
        jobs = session.scalars(select(Job)).all()
        return recommend(candidate, jobs, session, **kwargs)


def test_strong_semantic_and_skill_match(db, offline_embeddings):
    cid = setup(db, [
        ("Python Engineer", "Python Python APIs", ["Python"], 0, True, "Remote"),
        ("SQL Analyst", "SQL reports", ["SQL"], 0, False, "Pune"),
    ], role="Python Engineer", location="Remote")
    before = offline_embeddings.calls
    result = run(db, cid, query="python", top_k=1, retrieval_k=2)
    assert result.total_eligible == 2
    assert result.retrieved_count == 2
    assert result.recommendations[0]["title"] == "Python Engineer"
    assert result.recommendations[0]["skill_score"] == 100
    assert result.recommendations[0]["semantic_score"] > 90
    assert "matched skills: python" in result.recommendations[0]["match_reason"]
    assert offline_embeddings.calls == before + 1  # Query only; no job re-encoding.


def test_skill_match_can_have_weaker_semantic_fit(db):
    cid = setup(db, [
        ("Backend Developer", "Python services", ["Python"], 0, True, "Remote"),
        ("AI Researcher", "AI AI AI", ["AI"], 0, True, "Remote"),
    ])
    result = run(db, cid, query="ai", top_k=2, retrieval_k=2)
    by_title = {item["title"]: item for item in result.recommendations}
    assert by_title["Backend Developer"]["skill_score"] == 100
    assert (by_title["Backend Developer"]["semantic_score"]
            < by_title["AI Researcher"]["semantic_score"])


def test_hard_filters_before_retrieval_and_empty_success(db, offline_embeddings):
    cid = setup(db, [
        ("Junior Remote", "Python", ["Python"], 0, True, " Bengaluru "),
        ("Unknown Remote", "Python", ["Python"], 0, None, "Bengaluru"),
        ("Senior Remote", "Python", ["Python"], 5, True, "Bengaluru"),
        ("Other City", "Python", ["Python"], 0, True, "Pune"),
    ])
    result = run(db, cid, query="python", remote_only=True,
                 strict_location="bengaluru", top_k=1)
    assert result.total_eligible == result.retrieved_count == 1
    assert result.recommendations[0]["title"] == "Junior Remote"
    before = offline_embeddings.calls
    empty = run(db, cid, query="python", strict_location="Mumbai")
    assert empty.total_eligible == empty.retrieved_count == 0
    assert empty.recommendations == []
    assert offline_embeddings.calls == before


def test_derived_query_missing_preferences_and_fewer_results(db):
    cid = setup(db, [("Python", "Python", ["Python"], 0, True, "Remote")],
                skills=[" SQL ", "Python", "python"])
    result = run(db, cid, top_k=5)
    assert result.query_used == "Skills: python, sql"
    assert result.total_eligible == result.retrieved_count == 1
    assert len(result.recommendations) == 1
    item = result.recommendations[0]
    assert item["role_score"] is None and item["location_score"] is None
    assert item["final_score"] >= item["semantic_score"] * 0.35


def test_retrieval_depth_and_ties_are_deterministic(db):
    cid = setup(db, [
        ("Same", "Python", ["Python"], 0, True, "Remote"),
        ("Same", "Python", ["Python"], 0, True, "Remote"),
        ("Same", "Python", ["Python"], 0, True, "Remote"),
    ])
    shallow = run(db, cid, query="python", top_k=1, retrieval_k=1)
    deep = run(db, cid, query="python", top_k=2, retrieval_k=3)
    assert shallow.retrieved_count == 1
    assert deep.retrieved_count == 3
    assert [r["job_id"] for r in deep.recommendations] == [1, 2]


def test_missing_stale_and_model_failure(db, monkeypatch):
    cid = setup(db, [("Python", "Python", ["Python"], 0, True, "Remote")])
    with db.begin() as session:
        job = session.scalar(select(Job))
        job.description = "Changed content"
    with pytest.raises(semantic.SemanticUnavailable, match="stale"):
        run(db, cid, query="python")
    with db.begin() as session:
        job = session.scalar(select(Job))
        semantic.sync_job_embedding(session, job)
        session.query(semantic.JobEmbedding).delete()
    with pytest.raises(semantic.SemanticUnavailable, match="missing"):
        run(db, cid, query="python")
    with db.begin() as session:
        semantic.sync_job_embedding(session, session.scalar(select(Job)))
    monkeypatch.setattr(semantic, "load_embedding_model",
                        lambda name: (_ for _ in ()).throw(RuntimeError("offline")))
    with pytest.raises(semantic.SemanticUnavailable, match="model unavailable"):
        run(db, cid, query="python")


def test_empty_effective_query_rejected(db):
    cid = setup(db, [("Python", "Python", ["Python"], 0, True, "Remote")],
                skills=["  "])
    with pytest.raises(ValueError, match="Effective search query"):
        run(db, cid)
