from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.db.models import Job
from app.schemas.job import JobCreate, JobResponse


router = APIRouter(
    prefix="/jobs",
    tags=["Jobs"]
)


@router.post(
    "/",
    response_model=JobResponse,
    status_code=201
)
def create_job(
    job: JobCreate,
    db: Session = Depends(get_db)
):

    from app.services.semantic import SemanticUnavailable, sync_job_embedding

    new_job = Job(**job.model_dump())
    try:
        db.add(new_job)
        db.flush()  # Assign the ID before storing its embedding.
        sync_job_embedding(db, new_job)
        db.commit()  # Job and embedding commit together.
        db.refresh(new_job)
    except SemanticUnavailable as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        db.rollback()
        raise
    return new_job


@router.get(
    "/",
    response_model=list[JobResponse]
)
def list_jobs(
    db: Session = Depends(get_db)
):

    return db.scalars(
        select(Job).order_by(Job.id)
    ).all()


@router.get(
    "/{job_id}",
    response_model=JobResponse
)
def get_job(
    job_id: int,
    db: Session = Depends(get_db)
):

    job = db.get(Job, job_id)

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Job not found"
        )

    return job
