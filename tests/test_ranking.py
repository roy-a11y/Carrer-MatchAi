from types import SimpleNamespace

from app.services.matcher import (
    calculate_match_score,
    normalize_skills,
    recommend_jobs,
)


def candidate(**changes):
    values = dict(
        id=1, skills=["Python"], experience=0,
        preferred_role=None, preferred_location=None,
    )
    values.update(changes)
    return SimpleNamespace(**values)


def job(job_id, **changes):
    values = dict(
        id=job_id, title="Engineer", skills=["Python"],
        min_experience=0, location="Remote", is_remote=True,
        company=None,
    )
    values.update(changes)
    return SimpleNamespace(**values)


def test_fresher_excludes_senior_and_unknown_requirements():
    results = recommend_jobs(candidate(experience=0), [
        job(1, min_experience=0), job(2, min_experience=5),
        job(3, min_experience=None),
    ])
    assert results.total_eligible == 1
    assert [item["job_id"] for item in results.matches] == [1]
    assert recommend_jobs(candidate(experience=None), [job(4, min_experience=1)]).total_eligible == 0


def test_remote_only_accepts_only_explicit_true():
    jobs = [job(1, is_remote=True), job(2, is_remote=False), job(3, is_remote=None)]
    assert [item["job_id"] for item in recommend_jobs(
        candidate(), jobs, remote_only=True
    ).matches] == [1]
    assert recommend_jobs(candidate(), jobs, remote_only=False).total_eligible == 3


def test_strict_location_is_trimmed_and_case_insensitive():
    jobs = [job(1, location="  Bengaluru "), job(2, location="Remote")]
    result = recommend_jobs(candidate(), jobs, strict_location=" bengaluru ")
    assert result.total_eligible == 1
    assert result.matches[0]["job_id"] == 1


def test_preferred_location_is_soft_and_remote_city_policy():
    profile = candidate(preferred_location=" Bengaluru ")
    result = recommend_jobs(profile, [
        job(1, location="Pune", is_remote=False),
        job(2, location="Remote", is_remote=True),
        job(3, location="bengaluru", is_remote=False),
    ])
    assert result.total_eligible == 3
    assert [item["job_id"] for item in result.matches] == [3, 2, 1]
    assert [item["location_score"] for item in result.matches] == [100.0, 50.0, 0.0]
    assert recommend_jobs(candidate(preferred_location="Remote"), [
        job(4, location="Remote", is_remote=None)
    ]).matches[0]["location_score"] == 0.0


def test_preferred_role_changes_order_without_llm():
    result = recommend_jobs(candidate(preferred_role=" AI Engineer "), [
        job(1, title="Backend Developer"),
        job(2, title="Senior AI Engineer"),
    ])
    assert [item["job_id"] for item in result.matches] == [2, 1]
    assert [item["role_score"] for item in result.matches] == [100.0, 0.0]


def test_skills_are_case_insensitive_and_unique():
    assert normalize_skills([" Python ", "python", " SQL "]) == {"python", "sql"}
    result = recommend_jobs(candidate(skills=[" python ", "PYTHON", "sql"]), [
        job(1, skills=["Python", "SQL", "sql", "Docker"])
    ]).matches[0]
    assert result["matched_skills"] == ["python", "sql"]
    assert result["missing_skills"] == ["docker"]
    assert result["skill_score"] == 66.67
    assert calculate_match_score(["Python"], []) == 0.0


def test_missing_preferences_are_neutral_and_weights_renormalize():
    result = recommend_jobs(candidate(), [job(1, skills=["Python", "SQL"])]).matches[0]
    assert result["skill_score"] == 50.0
    assert result["role_score"] is None
    assert result["location_score"] is None
    assert result["final_score"] == 50.0


def test_empty_requirements_omit_skill_factor():
    result = recommend_jobs(candidate(preferred_role="AI Engineer"), [
        job(1, title="AI Engineer", skills=[])
    ]).matches[0]
    assert result["skill_score"] is None
    assert result["final_score"] == 100.0
    no_evidence = recommend_jobs(candidate(), [job(2, skills=[])]).matches[0]
    assert no_evidence["final_score"] == 0.0


def test_ties_use_job_id_and_top_k_follows_ranking():
    result = recommend_jobs(candidate(), [
        job(3, skills=["Python"]),
        job(2, skills=["Python"]),
        job(1, skills=["SQL"]),
        job(4, skills=["Python"], min_experience=5),
    ], top_k=2)
    assert result.total_eligible == 3
    assert [item["job_id"] for item in result.matches] == [2, 3]


def test_no_eligible_jobs_returns_empty_result():
    result = recommend_jobs(candidate(), [job(1, min_experience=10)])
    assert result.total_eligible == 0
    assert result.matches == []
