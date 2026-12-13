from jobpilot.models import SearchQuery
from jobpilot.providers.jsearch import JSearchProvider

SAMPLE = {
    "job_id": "abc123",
    "job_title": "Backend Engineer (Python)",
    "employer_name": "Swiggy",
    "job_city": "Bengaluru",
    "job_state": "Karnataka",
    "job_country": "IN",
    "job_apply_link": "https://careers.swiggy.com/123",
    "job_description": "Build APIs with FastAPI...",
    "job_posted_at_datetime_utc": "2026-12-08T06:30:00.000Z",
    "job_min_salary": None,
    "job_max_salary": None,
    "job_salary_currency": None,
    "job_is_remote": False,
    "job_employment_type": "FULLTIME",
    "job_publisher": "LinkedIn",
}


def test_parse_job():
    job = JSearchProvider.parse_job(SAMPLE)
    assert job.id == "jsearch:abc123"
    assert job.company == "Swiggy"
    assert job.location == "Bengaluru, Karnataka"
    assert job.posted_at.day == 8
    assert job.salary_text() == "Not disclosed"
    assert job.publisher == "LinkedIn"


def test_search_handles_v2_response_shape():
    from unittest.mock import MagicMock
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=200, ok=True, json=lambda: {"data": {"jobs": [SAMPLE]}})
    jobs = JSearchProvider(api_key="k", session=session).search(SearchQuery("python"))
    assert len(jobs) == 1 and jobs[0].company == "Swiggy"


def test_build_params():
    p = JSearchProvider(api_key="k").build_params(
        SearchQuery("react developer", "Pune", remote_only=True, date_posted="week")
    )
    assert p["query"] == "react developer in Pune"
    assert p["country"] == "in"
    assert p["date_posted"] == "week"
    assert p["work_from_home"] == "true"


def test_not_configured():
    assert not JSearchProvider(api_key="").is_configured()
