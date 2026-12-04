"""Independent checks of the user-visible agent response against database facts."""
from typing import Any

from pydantic import ValidationError

from app.db.models import Candidate, Job
from app.services.career_agent import AgentResponse
from app.services.matcher import is_eligible, normalize_skills


def check_agent_response(raw: dict[str, Any], candidate: Candidate, jobs: list[Job],
                         *, remote_only: bool = False, strict_location: str | None = None) -> dict[str, bool]:
    try:
        response = AgentResponse.model_validate(raw)
    except ValidationError:
        return {name: False for name in ("schema_compliant", "valid_job_ids", "filters_respected", "grounded_claims")}
    by_id = {job.id: job for job in jobs}
    ids = [item.job_id for item in response.recommended_jobs]
    valid_ids = len(ids) == len(set(ids)) and all(job_id in by_id for job_id in ids)
    eligible = valid_ids and all(is_eligible(candidate, by_id[job_id], remote_only, strict_location) for job_id in ids)
    grounded = valid_ids
    for item in response.recommended_jobs:
        job = by_id.get(item.job_id)
        if job is None:
            grounded = False
            continue
        matched = sorted(normalize_skills(candidate.skills) & normalize_skills(job.skills))
        missing = sorted(normalize_skills(job.skills) - normalize_skills(candidate.skills))
        explanation = ("Matched skills: " + ", ".join(matched) + "." if matched
                       else "No required skills matched.")
        if not normalize_skills(job.skills):
            explanation = "No required skills are listed for this job."
        grounded &= (item.title == job.title and item.company == job.company
                     and item.location == job.location and item.is_remote == job.is_remote
                     and item.missing_skills == missing and item.explanation == explanation)
    count_claim = (f"Found {len(ids)} matching job(s)." if ids else "No matching jobs found.")
    grounded &= response.answer.startswith(count_claim)
    return {"schema_compliant": True, "valid_job_ids": valid_ids,
            "filters_respected": bool(eligible), "grounded_claims": bool(grounded)}
