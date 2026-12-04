import json

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import Job, JobEmbedding
from app.config import get_settings
from scripts import seed_jobs as seed_module


def isolated_seed_database(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool)
    sessions = sessionmaker(bind=engine, autoflush=False)
    monkeypatch.setattr(seed_module, "engine", engine)
    monkeypatch.setattr(seed_module, "SessionLocal", sessions)
    Base.metadata.create_all(bind=engine)
    return sessions


def write_jobs(path, records):
    path.write_text(json.dumps(records), encoding="utf-8")


def test_seed_twice_preserves_ids_and_other_fields(tmp_path, monkeypatch):
    sessions = isolated_seed_database(monkeypatch)
    with sessions.begin() as session:
        session.add(Job(
            title="Engineer", description="First role", skills=["Python"],
            location="Remote", min_experience=1, company="Old company",
            is_remote=None,
        ))

    with sessions() as session:
        original_id = session.scalar(select(Job.id))

    data_file = tmp_path / "jobs.json"
    records = [
        {
            "seed_key": "demo-job-001", "title": "Engineer",
            "description": "First role", "skills": ["Python"],
            "location": "Remote", "min_experience": 1,
            "company": "New company", "is_remote": True,
        },
        {
            "seed_key": "demo-job-002", "title": "Engineer",
            "description": "Different role", "skills": ["SQL"],
            "location": "Remote", "min_experience": 2,
            "company": None, "is_remote": None,
        },
    ]
    write_jobs(data_file, records)
    seed_module.seed_jobs(data_file)
    seed_module.seed_jobs(data_file)

    # The stable key still identifies the original row if source prose changes.
    records[0]["description"] = "Edited source description"
    write_jobs(data_file, records)
    seed_module.seed_jobs(data_file)

    with sessions() as session:
        jobs = session.scalars(select(Job).order_by(Job.id)).all()
        assert len(jobs) == 2
        assert jobs[0].id == original_id
        assert jobs[0].seed_key == "demo-job-001"
        assert jobs[0].company == "New company"
        assert jobs[0].is_remote is True
        assert jobs[0].description == "First role"
        assert jobs[0].skills == ["Python"]
        assert jobs[0].min_experience == 1
        assert jobs[1].seed_key == "demo-job-002"
        assert jobs[1].description == "Different role"
        assert jobs[1].skills == ["SQL"]
        assert session.get(JobEmbedding, (jobs[1].id, get_settings().embedding_model)) is not None


def test_ambiguous_legacy_match_rolls_back_all_changes(tmp_path, monkeypatch):
    sessions = isolated_seed_database(monkeypatch)
    with sessions.begin() as session:
        session.add_all([
            Job(title="Unique", description="First", skills=["Python"],
                location="Remote", min_experience=0, company="Original"),
            Job(title="Duplicate", description="Same", skills=["SQL"],
                location="Remote", min_experience=0),
            Job(title="Duplicate", description="Same", skills=["SQL"],
                location="Remote", min_experience=0),
        ])

    data_file = tmp_path / "jobs.json"
    write_jobs(data_file, [
        {"seed_key": "demo-job-001", "title": "Unique",
         "description": "First", "skills": ["Python"],
         "location": "Remote", "min_experience": 0,
         "company": "Changed", "is_remote": True},
        {"seed_key": "demo-job-002", "title": "Duplicate",
         "description": "Same", "skills": ["SQL"],
         "location": "Remote", "min_experience": 0,
         "company": None, "is_remote": None},
    ])

    with pytest.raises(ValueError, match="Ambiguous legacy match"):
        seed_module.seed_jobs(data_file)

    with sessions() as session:
        jobs = session.scalars(select(Job).order_by(Job.id)).all()
        assert len(jobs) == 3
        assert jobs[0].company == "Original"
        assert jobs[0].seed_key is None
        assert all(job.seed_key is None for job in jobs)
