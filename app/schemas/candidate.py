from pydantic import BaseModel, ConfigDict, Field


class CandidateCreate(BaseModel):
    name: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    experience: int = Field(default=0, ge=0)
    preferred_location: str | None = None
    preferred_role: str | None = Field(default=None, max_length=200)


class CandidateResponse(CandidateCreate):
    id: int

    model_config = ConfigDict(from_attributes=True)
