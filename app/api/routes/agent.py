"""Conversation API; orchestration lives in the service layer."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.services.career_agent import AgentError, AgentResponse, chat

router = APIRouter(prefix="/agent", tags=["Agent"])


class ChatRequest(BaseModel):
    candidate_id: int = Field(gt=0)
    session_id: str | None = Field(default=None, min_length=36, max_length=36)
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("message")
    @classmethod
    def nonblank_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message cannot be blank")
        return value


@router.post("/chat", response_model=AgentResponse)
def agent_chat(request: ChatRequest, db: Session = Depends(get_db)) -> AgentResponse:
    try:
        return chat(request.candidate_id, request.session_id, request.message, db)
    except AgentError as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
