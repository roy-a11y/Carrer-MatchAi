from types import SimpleNamespace

from app.services.matcher import (
    normalize_skills,
    calculate_match_score,
    rank_jobs
)


def test_normalize_skills():

    result = normalize_skills([
        " Python ",
        "python",
        "SQL"
    ])

    assert result == {"python", "sql"}


def test_match_score():

    score = calculate_match_score(
        ["Python", "SQL"],
        ["Python", "SQL", "FastAPI"]
    )

    assert score == 66.67


def test_empty_required_skills():

    score = calculate_match_score(
        ["Python"],
        []
    )

    assert score == 0.0


def test_experience_filter():

    candidate = SimpleNamespace(
        id=1,
        skills=["Python"],
        experience=0,
        preferred_location=None
    )

    jobs = [
        SimpleNamespace(
            id=1,
            title="Junior Developer",
            skills=["Python"],
            min_experience=0,
            location="Remote"
        ),
        SimpleNamespace(
            id=2,
            title="Senior Developer",
            skills=["Python"],
            min_experience=5,
            location="Remote"
        )
    ]

    results = rank_jobs(candidate, jobs)

    assert len(results) == 1
    assert results[0]["job_id"] == 1