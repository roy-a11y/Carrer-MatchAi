import json
from pathlib import Path

from pydantic import Field
from sqlalchemy import select

from app.db.database import Base, SessionLocal, engine
from app.db.models import Job
from app.schemas.job import JobCreate
from app.services.semantic import sync_job_embedding


DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "jobs.json"


class SeedJob(JobCreate):
    seed_key: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9][a-z0-9-]*$")


def load_jobs(file_path: Path) -> list[SeedJob]:
    """Load jobs and reject duplicate source identifiers before writing."""
    data = json.loads(file_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Jobs JSON must contain a list of jobs.")

    jobs = [SeedJob.model_validate(item) for item in data]
    keys = [job.seed_key for job in jobs]
    if len(keys) != len(set(keys)):
        raise ValueError("Jobs JSON contains duplicate seed_key values.")
    return jobs


def job_key(job: Job | SeedJob) -> tuple:
    """Match legacy unkeyed rows using the verified original job fields."""
    return (
        job.title.strip().casefold(),
        job.location.strip().casefold(),
        job.description.strip().casefold(),
        tuple(sorted(skill.strip().casefold() for skill in job.skills)),
        job.min_experience,
    )


def seed_jobs(file_path: Path = DATA_FILE) -> None:
    """Update seed-owned metadata and insert new jobs in one transaction."""
    jobs = load_jobs(file_path)
    Base.metadata.create_all(bind=engine)

    added = 0
    linked = 0
    updated = 0
    unchanged = 0

    with SessionLocal() as session:
        try:
            with session.begin():
                existing_jobs = session.scalars(select(Job)).all()
                by_seed_key = {
                    job.seed_key: job for job in existing_jobs if job.seed_key is not None
                }
                by_legacy_key: dict[tuple, list[Job]] = {}
                for existing_job in existing_jobs:
                    by_legacy_key.setdefault(job_key(existing_job), []).append(existing_job)

                for job in jobs:
                    existing_job = by_seed_key.get(job.seed_key)
                    if existing_job is None:
                        matches = by_legacy_key.get(job_key(job), [])
                        if len(matches) > 1:
                            raise ValueError(
                                f"Ambiguous legacy match for {job.seed_key}; no changes saved."
                            )
                        if matches:
                            existing_job = matches[0]
                            if existing_job.seed_key is not None:
                                raise ValueError(
                                    f"Job already belongs to {existing_job.seed_key}; "
                                    f"cannot assign {job.seed_key}."
                                )
                            existing_job.seed_key = job.seed_key
                            by_seed_key[job.seed_key] = existing_job
                            linked += 1
                        else:
                            new_job = Job(**job.model_dump())
                            session.add(new_job)
                            session.flush()
                            sync_job_embedding(session, new_job)
                            by_seed_key[job.seed_key] = new_job
                            by_legacy_key.setdefault(job_key(new_job), []).append(new_job)
                            added += 1
                            continue

                    if (existing_job.company, existing_job.is_remote) == (
                        job.company, job.is_remote
                    ):
                        unchanged += 1
                    else:
                        existing_job.company = job.company
                        existing_job.is_remote = job.is_remote
                        updated += 1
        except Exception:
            session.rollback()
            raise

    print(
        f"Jobs added: {added} | Linked: {linked} | "
        f"Updated: {updated} | Unchanged: {unchanged}"
    )


if __name__ == "__main__":
    seed_jobs()
