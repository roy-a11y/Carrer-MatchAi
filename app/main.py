from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.db.database import Base, engine
from app.db import models
from app.observability import request_metrics

from app.api.routes import (
    jobs,
    candidates,
    matches,
    agent
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    Base.metadata.create_all(bind=engine)

    yield


def create_app() -> FastAPI:

    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        lifespan=lifespan
    )

    app.middleware("http")(request_metrics)

    app.include_router(jobs.router)
    app.include_router(candidates.router)
    app.include_router(matches.router)
    app.include_router(agent.router)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "application": settings.app_name
        }

    return app


app = create_app()
