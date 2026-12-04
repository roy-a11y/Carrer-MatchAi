from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.db.models import Candidate, Job
from app.services.matcher import recommend_jobs


router = APIRouter(prefix="/matches", tags=["Matches"])


class MatchRequest(BaseModel):
    candidate_id: int = Field(gt=0)
    top_k: int = Field(default=5, ge=1, le=100)
    remote_only: bool = False
    strict_location: str | None = Field(default=None, min_length=1)

    @field_validator("strict_location")
    @classmethod
    def strip_strict_location(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("strict_location cannot be blank")
        return value


class MatchItem(BaseModel):
    job_id: int
    title: str
    company: str | None
    location: str
    is_remote: bool | None
    matched_skills: list[str]
    missing_skills: list[str]
    skill_score: float | None
    role_score: float | None
    location_score: float | None
    final_score: float
    match_score: float  # Legacy skill-only score for existing clients.
    location_match: bool  # Legacy exact-location flag.


class MatchResponse(BaseModel):
    candidate_id: int
    total: int  # Legacy count of returned matches.
    total_eligible: int
    returned: int
    matches: list[MatchItem]


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query cannot be blank")
        return value


@router.post("/rank", response_model=MatchResponse)
def match_candidate(
    request: MatchRequest,
    db: Session = Depends(get_db),
) -> MatchResponse:
    candidate = db.get(Candidate, request.candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate not found")

    jobs = db.scalars(select(Job)).all()
    result = recommend_jobs(
        candidate,
        jobs,
        top_k=request.top_k,
        remote_only=request.remote_only,
        strict_location=request.strict_location,
    )
    return MatchResponse(
        candidate_id=candidate.id,
        total=len(result.matches),
        total_eligible=result.total_eligible,
        returned=len(result.matches),
        matches=result.matches,
    )


@router.post("/semantic")
def search_jobs(
    request: SemanticSearchRequest,
    db: Session = Depends(get_db)
):

    from app.services.semantic import SemanticUnavailable, semantic_search

    jobs = db.scalars(select(Job)).all()
    try:
        results = semantic_search(request.query, jobs, db, request.top_k)
    except SemanticUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {"query": request.query, "results": results}


class RecommendRequest(BaseModel):
    candidate_id: int = Field(gt=0)
    query: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_k: int | None = Field(default=None, ge=1, le=100)
    candidate_count: int | None = Field(default=None, ge=1, le=100)
    remote_only: bool = False
    strict_location: str | None = None

    @field_validator("query", "strict_location")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Text parameter cannot be blank")
        return value

    @field_validator("candidate_count")
    @classmethod
    def validate_candidate_count(cls, value: int | None) -> int | None:
        return value


    @model_validator(mode="after")
    def validate_retrieval_count(self):
        if self.retrieval_k is not None and self.candidate_count is not None:
            raise ValueError("Use retrieval_k or candidate_count, not both")
        count = self.retrieval_k if self.retrieval_k is not None else self.candidate_count
        if count is not None and count < self.top_k:
            raise ValueError("retrieval_k must be at least top_k")
        return self


class RecommendItem(BaseModel):
    job_id: int
    title: str
    company: str | None
    location: str
    is_remote: bool | None
    matched_skills: list[str]
    missing_skills: list[str]
    semantic_score: float
    skill_score: float | None
    role_score: float | None
    location_score: float | None
    final_score: float
    match_reason: str


class RecommendResponse(BaseModel):
    candidate_id: int
    query_used: str
    total_eligible: int
    retrieved_count: int
    returned_count: int
    recommendations: list[RecommendItem]


@router.post("/recommend", response_model=RecommendResponse)
def recommend_candidate(request: RecommendRequest, db: Session = Depends(get_db)):
    from app.services.recommendation import recommend
    from app.services.semantic import SemanticUnavailable

    candidate = db.get(Candidate, request.candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate not found")
    jobs = db.scalars(select(Job)).all()
    count = request.retrieval_k if request.retrieval_k is not None else request.candidate_count
    try:
        result = recommend(
            candidate, jobs, db, query=request.query, top_k=request.top_k,
            retrieval_k=count, remote_only=request.remote_only,
            strict_location=request.strict_location,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SemanticUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RecommendResponse(
        candidate_id=candidate.id, query_used=result.query_used,
        total_eligible=result.total_eligible, retrieved_count=result.retrieved_count,
        returned_count=len(result.recommendations),
        recommendations=result.recommendations,
    )
