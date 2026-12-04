from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.db.models import Candidate
from app.schemas.candidate import (
    CandidateCreate,
    CandidateResponse
)


router = APIRouter(
    prefix="/candidates",
    tags=["Candidates"]
)


@router.post(
    "/",
    response_model=CandidateResponse,
    status_code=201
)
def create_candidate(
    candidate: CandidateCreate,
    db: Session = Depends(get_db)
):

    new_candidate = Candidate(
        **candidate.model_dump()
    )

    db.add(new_candidate)
    db.commit()
    db.refresh(new_candidate)

    return new_candidate


@router.get(
    "/{candidate_id}",
    response_model=CandidateResponse
)
def get_candidate(
    candidate_id: int,
    db: Session = Depends(get_db)
):

    candidate = db.get(
        Candidate,
        candidate_id
    )

    if not candidate:
        raise HTTPException(
            status_code=404,
            detail="Candidate not found"
        )

    return candidate