"""Deterministic eligibility checks and personalized job ranking."""

from collections.abc import Iterable
from dataclasses import dataclass
import re
from time import perf_counter

from app.db.models import Candidate, Job
from app.observability import record_elapsed


SKILL_WEIGHT = 60.0
ROLE_WEIGHT = 25.0
LOCATION_WEIGHT = 15.0
REMOTE_CITY_SCORE = 50.0


@dataclass(frozen=True)
class RecommendationResults:
    total_eligible: int
    matches: list[dict[str, object]]


def normalize_text(value: str | None) -> str:
    return (value or "").strip().casefold()


def normalize_skills(skills: list[str] | None) -> set[str]:
    return {normalized for skill in (skills or []) if (normalized := normalize_text(skill))}


def role_tokens(value: str | None) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalize_text(value)))


def calculate_match_score(
    candidate_skills: list[str] | None,
    required_skills: list[str] | None,
) -> float:
    """Return required-skill coverage; zero when no skills are required."""
    required = normalize_skills(required_skills)
    if not required:
        return 0.0
    matched = normalize_skills(candidate_skills) & required
    return round(100.0 * len(matched) / len(required), 2)


def role_relevance(preferred_role: str | None, title: str) -> float | None:
    preferred = role_tokens(preferred_role)
    if not preferred:
        return None
    return round(100.0 * len(preferred & role_tokens(title)) / len(preferred), 2)


def location_relevance(
    preferred_location: str | None,
    job_location: str,
    is_remote: bool | None,
) -> float | None:
    preferred = normalize_text(preferred_location)
    if not preferred:
        return None
    if preferred == "remote":
        return 100.0 if is_remote is True else 0.0
    if preferred == normalize_text(job_location):
        return 100.0
    if is_remote is True:
        return REMOTE_CITY_SCORE
    return 0.0


def is_eligible(
    candidate: Candidate,
    job: Job,
    remote_only: bool = False,
    strict_location: str | None = None,
) -> bool:
    """Unknown job experience requirements are excluded conservatively."""
    required_experience = job.min_experience
    if required_experience is None or required_experience < 0:
        return False
    candidate_experience = candidate.experience
    if candidate_experience is None or candidate_experience < 0:
        candidate_experience = 0
    if candidate_experience < required_experience:
        return False
    if remote_only and getattr(job, "is_remote", None) is not True:
        return False
    if strict_location and normalize_text(job.location) != normalize_text(strict_location):
        return False
    return True


def score_job(candidate: Candidate, job: Job) -> dict[str, object]:
    candidate_skills = normalize_skills(candidate.skills)
    required_skills = normalize_skills(job.skills)
    matched = sorted(candidate_skills & required_skills)
    missing = sorted(required_skills - candidate_skills)

    skill_score = calculate_match_score(candidate.skills, job.skills) if required_skills else None
    role_score = role_relevance(getattr(candidate, "preferred_role", None), job.title)
    location_score = location_relevance(
        candidate.preferred_location, job.location, getattr(job, "is_remote", None)
    )

    applicable = [
        (weight, score)
        for weight, score in (
            (SKILL_WEIGHT, skill_score),
            (ROLE_WEIGHT, role_score),
            (LOCATION_WEIGHT, location_score),
        )
        if score is not None
    ]
    total_weight = sum(weight for weight, _ in applicable)
    final_score = (
        round(sum(weight * score for weight, score in applicable) / total_weight, 2)
        if total_weight
        else 0.0
    )
    exact_location_match = bool(
        normalize_text(candidate.preferred_location)
        and normalize_text(candidate.preferred_location) == normalize_text(job.location)
    )

    return {
        "job_id": job.id,
        "title": job.title,
        "company": getattr(job, "company", None),
        "location": job.location,
        "is_remote": getattr(job, "is_remote", None),
        "matched_skills": matched,
        "missing_skills": missing,
        "skill_score": skill_score,
        "role_score": role_score,
        "location_score": location_score,
        "final_score": final_score,
        "match_score": skill_score if skill_score is not None else 0.0,
        "location_match": exact_location_match,
    }


def recommend_jobs(
    candidate: Candidate,
    jobs: Iterable[Job],
    top_k: int = 5,
    remote_only: bool = False,
    strict_location: str | None = None,
) -> RecommendationResults:
    """Filter, score, sort, then limit; keep the pre-limit eligible count."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    ranking_started = perf_counter()
    eligible = [
        job for job in jobs
        if is_eligible(candidate, job, remote_only, strict_location)
    ]
    ranked = [score_job(candidate, job) for job in eligible]
    ranked.sort(key=lambda item: (-item["final_score"], item["job_id"]))
    record_elapsed("ranking", ranking_started)
    return RecommendationResults(total_eligible=len(eligible), matches=ranked[:top_k])


def rank_jobs(
    candidate: Candidate,
    jobs: Iterable[Job],
    top_k: int = 5,
    remote_only: bool = False,
    strict_location: str | None = None,
) -> list[dict[str, object]]:
    """Preserve the existing service entry point for callers."""
    return recommend_jobs(candidate, jobs, top_k, remote_only, strict_location).matches
