"""Request-scoped timing and privacy-safe structured API logs."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
from time import perf_counter
from uuid import uuid4

from fastapi import Request

_stages: ContextVar[dict[str, float] | None] = ContextVar("stage_timings", default=None)
_logger = logging.getLogger("uvicorn.error")


@contextmanager
def timed_stage(name: str):
    started = perf_counter()
    try:
        yield
    finally:
        record_elapsed(name, started)


def record_elapsed(name: str, started: float) -> None:
    stages = _stages.get()
    if stages is not None:
        stages[name] = stages.get(name, 0.0) + (perf_counter() - started) * 1000


async def request_metrics(request: Request, call_next):
    request_id = uuid4().hex
    started = perf_counter()
    token = _stages.set({})
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        route = request.scope.get("route")
        endpoint = route.path if route is not None else "<unmatched>"
        fields = {"event": "api_request", "request_id": request_id,
                  "endpoint": endpoint, "status": status,
                  "duration_ms": round((perf_counter() - started) * 1000, 3),
                  "stage_ms": {key: round(value, 3) for key, value in (_stages.get() or {}).items()}}
        _logger.info(json.dumps(fields, separators=(",", ":")))
        _stages.reset(token)
