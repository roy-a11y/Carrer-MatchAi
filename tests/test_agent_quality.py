from app.db.models import Candidate, Job
from app.services.agent_quality import check_agent_response


def fixtures():
    candidate = Candidate(id=1, name="Demo", skills=["Python", "SQL"], experience=0)
    job = Job(id=2, title="Python Analyst", description="Data", skills=["Python", "Excel"],
              location="Remote", min_experience=0, company="Demo Co", is_remote=True)
    response = {"session_id": "demo", "answer": "Found 1 matching job(s).",
                "recommended_jobs": [{"job_id": 2, "title": "Python Analyst", "company": "Demo Co",
                                       "location": "Remote", "is_remote": True,
                                       "explanation": "Matched skills: python.", "missing_skills": ["excel"]}],
                "tools_used": ["recommend_jobs"], "source": "llm"}
    return candidate, job, response


def test_quality_checks_pass_on_database_facts():
    candidate, job, response = fixtures()
    assert all(check_agent_response(response, candidate, [job], remote_only=True).values())


def test_quality_checks_detect_fabrication_and_filter_violation():
    candidate, job, response = fixtures()
    response["recommended_jobs"][0]["company"] = "Invented"
    assert not check_agent_response(response, candidate, [job])["grounded_claims"]
    response["recommended_jobs"][0]["company"] = "Demo Co"
    job.is_remote = None
    assert not check_agent_response(response, candidate, [job], remote_only=True)["filters_respected"]
    response["recommended_jobs"][0]["job_id"] = 999
    assert not check_agent_response(response, candidate, [job])["valid_job_ids"]


def test_quality_check_rejects_invalid_schema():
    candidate, job, response = fixtures()
    response["recommended_jobs"] = "not a list"
    assert not check_agent_response(response, candidate, [job])["schema_compliant"]
