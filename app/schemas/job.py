from pydantic import BaseModel, ConfigDict, Field


class JobCreate(BaseModel):
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    location: str = Field(min_length=1)
    min_experience: int = Field(default=0, ge=0)
    company: str | None = Field(default=None, max_length=200)
    is_remote: bool | None = None


class JobResponse(JobCreate):
    id: int

    model_config = ConfigDict(from_attributes=True)
