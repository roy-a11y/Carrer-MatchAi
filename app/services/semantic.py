"""Persistent job embeddings and exact in-memory cosine search."""
import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Job, JobEmbedding
from app.observability import timed_stage


class SemanticUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


def job_content(job: Job) -> str:
    return f"{job.title}\n{job.description}\nSkills: {', '.join(job.skills)}"


def content_hash(job: Job) -> str:
    return hashlib.sha256(job_content(job).encode("utf-8")).hexdigest()


def validated_vector(values, expected_dimensions: int | None = None) -> np.ndarray:
    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SemanticUnavailable("Invalid embedding vector") from exc
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise SemanticUnavailable("Invalid embedding vector")
    if expected_dimensions is not None and vector.size != expected_dimensions:
        raise SemanticUnavailable("Embedding dimensions do not match")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise SemanticUnavailable("Invalid embedding magnitude")
    return vector / norm


def encode_text(model, text: str) -> np.ndarray:
    try:
        encoded = model.encode([text], normalize_embeddings=True)
        if len(encoded) != 1:
            raise SemanticUnavailable("Embedding model returned an invalid batch")
        return validated_vector(encoded[0])
    except SemanticUnavailable:
        raise
    except Exception as exc:
        raise SemanticUnavailable("Embedding model unavailable") from exc


def sync_job_embedding(session: Session, job: Job, model_name: str | None = None) -> bool:
    """Return True when generated, False when a valid current vector was reused."""
    model_name = model_name or get_settings().embedding_model
    if job.id is None:
        raise ValueError("Job must be flushed before embedding")
    digest = content_hash(job)
    record = session.get(JobEmbedding, (job.id, model_name))
    if record is not None and record.content_hash == digest:
        validated_vector(record.vector, record.dimensions)
        return False

    try:
        model = load_embedding_model(model_name)
    except Exception as exc:
        raise SemanticUnavailable("Embedding model unavailable") from exc
    vector = encode_text(model, job_content(job))
    if record is None:
        record = JobEmbedding(job_id=job.id, embedding_model=model_name)
        session.add(record)
    record.vector = vector.tolist()  # JSON array is portable across SQLite and other SQL DBs.
    record.dimensions = int(vector.size)
    record.content_hash = digest
    record.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)  # UTC in SQLite
    return True


def persisted_cosine_scores(query: str, jobs: list[Job], session: Session) -> dict[int, float]:
    """Validate the supplied job set and encode the query exactly once."""
    if not query or not query.strip():
        raise ValueError("Query must be nonblank")
    if not jobs:
        return {}
    model_name = get_settings().embedding_model
    records = {
        row.job_id: row
        for row in session.query(JobEmbedding).filter_by(embedding_model=model_name).all()
    }
    missing = [job.id for job in jobs if job.id not in records]
    stale = [job.id for job in jobs if job.id in records and records[job.id].content_hash != content_hash(job)]
    if missing or stale:
        raise SemanticUnavailable(
            f"Embeddings missing or stale: {len(missing)} missing, {len(stale)} stale. Run backfill."
        )
    dimensions = {records[job.id].dimensions for job in jobs}
    if len(dimensions) != 1:
        raise SemanticUnavailable("Stored embedding dimensions disagree")
    dimension = dimensions.pop()
    stored = [validated_vector(records[job.id].vector, dimension) for job in jobs]
    try:
        model = load_embedding_model(model_name)
    except Exception as exc:
        raise SemanticUnavailable("Embedding model unavailable") from exc
    query_vector = encode_text(model, query.strip())
    validated_vector(query_vector, dimension)
    return {
        job.id: float(np.dot(vector, query_vector))
        for job, vector in zip(jobs, stored)
    }


def semantic_search(query: str, jobs: list[Job], session: Session, top_k: int = 5) -> list[dict]:
    if not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100")
    with timed_stage("embedding_retrieval"):
        scores = persisted_cosine_scores(query, jobs, session)
    results = [
        {"job_id": job.id, "title": job.title, "location": job.location,
         "similarity_score": round(scores[job.id], 4)}
        for job in jobs
    ]
    results.sort(key=lambda item: (-item["similarity_score"], item["job_id"]))
    return results[:top_k]
