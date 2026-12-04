"""Filter-first semantic retrieval with deterministic personalized reranking."""
from dataclasses import dataclass
from time import perf_counter

from sqlalchemy.orm import Session

from app.db.models import Candidate, Job
from app.services.matcher import is_eligible, normalize_skills, score_job
from app.services.semantic import persisted_cosine_scores
from app.observability import record_elapsed, timed_stage


SEMANTIC_WEIGHT = 35.0
SKILL_WEIGHT = 40.0
ROLE_WEIGHT = 15.0
LOCATION_WEIGHT = 10.0


@dataclass(frozen=True)
class Recommendations:
    query_used: str
    total_eligible: int
    retrieved_count: int
    recommendations: list[dict[str, object]]


def effective_query(candidate: Candidate, query: str | None) -> str:
    if query is not None:
        result = query.strip()
    else:
        parts = []
        role = (candidate.preferred_role or "").strip()
        if role:
            parts.append(f"Role: {role}")
        skills = sorted(normalize_skills(candidate.skills))
        if skills:
            parts.append("Skills: " + ", ".join(skills))
        result = ". ".join(parts)
    if not result:
        raise ValueError("Effective search query cannot be blank")
    return result


def match_reason(details: dict[str, object], semantic_score: float) -> str:
    matched = details["matched_skills"]
    if matched:
        skills = "matched skills: " + ", ".join(matched)
    elif details["skill_score"] is None:
        skills = "no required skills listed"
    else:
        skills = "no required skills matched"
    parts = [f"Semantic fit {semantic_score:.0f}/100", skills]
    if details["role_score"] is not None:
        parts.append(f"role fit {details['role_score']:.0f}/100")
    if details["location_score"] is not None:
        parts.append(f"location fit {details['location_score']:.0f}/100")
    return "; ".join(parts) + "."


def recommend(
    candidate: Candidate,
    jobs: list[Job],
    session: Session,
    query: str | None = None,
    top_k: int = 5,
    retrieval_k: int | None = None,
    remote_only: bool = False,
    strict_location: str | None = None,
) -> Recommendations:
    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")
    retrieval_k = retrieval_k if retrieval_k is not None else top_k * 5
    if not top_k <= retrieval_k <= 100:
        raise ValueError("retrieval_k must be between top_k and 100")
    query_used = effective_query(candidate, query)
    eligible = [
        job for job in jobs
        if is_eligible(candidate, job, remote_only, strict_location)
    ]
    if not eligible:
        return Recommendations(query_used, 0, 0, [])

    with timed_stage("embedding_retrieval"):
        cosine = persisted_cosine_scores(query_used, eligible, session)
    ranking_started = perf_counter()
    retrieved = sorted(eligible, key=lambda job: (-cosine[job.id], job.id))[:retrieval_k]
    scored = []
    for job in retrieved:
        details = score_job(candidate, job)
        semantic_score = round(50.0 * (max(-1.0, min(1.0, cosine[job.id])) + 1.0), 2)
        factors = [(SEMANTIC_WEIGHT, semantic_score)]
        for weight, key in (
            (SKILL_WEIGHT, "skill_score"),
            (ROLE_WEIGHT, "role_score"),
            (LOCATION_WEIGHT, "location_score"),
        ):
            if details[key] is not None:
                factors.append((weight, details[key]))
        details["semantic_score"] = semantic_score
        details["final_score"] = round(
            sum(weight * value for weight, value in factors)
            / sum(weight for weight, _ in factors), 2
        )
        details["match_reason"] = match_reason(details, semantic_score)
        scored.append({key: details[key] for key in (
            "job_id", "title", "company", "location", "is_remote",
            "matched_skills", "missing_skills", "semantic_score", "skill_score",
            "role_score", "location_score", "final_score", "match_reason",
        )})
    scored.sort(key=lambda item: (-item["final_score"], item["job_id"]))
    record_elapsed("ranking", ranking_started)
    return Recommendations(query_used, len(eligible), len(retrieved), scored[:top_k])
