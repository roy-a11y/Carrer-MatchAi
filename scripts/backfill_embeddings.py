"""Backfill or refresh persisted embeddings for the configured model."""
from sqlalchemy import select

from app.db.database import SessionLocal
from app.db.models import Job
from app.services.semantic import sync_job_embedding


def backfill(session_factory=SessionLocal) -> tuple[int, int]:
    generated = reused = 0
    with session_factory() as session:
        try:
            with session.begin():
                for job in session.scalars(select(Job).order_by(Job.id)):
                    if sync_job_embedding(session, job):
                        generated += 1
                    else:
                        reused += 1
        except Exception:
            session.rollback()
            raise
    return generated, reused


if __name__ == "__main__":
    generated, reused = backfill()
    print(f"Generated: {generated} | Reused: {reused}")
