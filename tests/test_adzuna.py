"""Tests for YOUR Adzuna exercise. Make these pass!

Run only these:  pytest tests/test_adzuna.py -v
"""
from unittest.mock import MagicMock

import pytest

from jobpilot.models import SearchQuery
from jobpilot.providers.adzuna import AdzunaProvider
from jobpilot.providers.base import ProviderError

SAMPLE = {
    "id": "4455",
    "title": "Data Analyst",
    "company": {"display_name": "Zomato"},
    "location": {"display_name": "Gurgaon, Haryana"},
    "description": "SQL, Python, dashboards...",
    "redirect_url": "https://www.adzuna.in/land/ad/4455",
    "created": "2026-12-09T10:15:00Z",
    "salary_min": 500000,
    "salary_max": 800000,
    "contract_time": "full_time",
}


def test_parse_job():
    job = AdzunaProvider.parse_job(SAMPLE)
    assert job.id == "adzuna:4455"
    assert job.source == "adzuna"
    assert job.title == "Data Analyst"
    assert job.company == "Zomato"
    assert job.location == "Gurgaon, Haryana"
    assert job.apply_url == "https://www.adzuna.in/land/ad/4455"
    assert job.posted_at.day == 9
    assert job.salary_currency == "INR"
    assert job.salary_text() == "INR 500,000 – 800,000"


def test_parse_job_handles_missing_fields():
    job = AdzunaProvider.parse_job({"id": "1", "title": "Dev", "redirect_url": "https://x"})
    assert job.company  # should fall back to something like "Unknown", not crash
    assert job.salary_currency is None


def test_build_params():
    p = AdzunaProvider("id", "key").build_params(
        SearchQuery("python", "Chennai", remote_only=True, date_posted="week", num_results=15)
    )
    assert p["app_id"] == "id" and p["app_key"] == "key"
    assert "python" in p["what"] and "remote" in p["what"]
    assert p["where"] == "Chennai"
    assert p["max_days_old"] == 7
    assert p["results_per_page"] == 15


def test_build_params_skips_empty_filters():
    p = AdzunaProvider("id", "key").build_params(SearchQuery("python"))
    assert "where" not in p
    assert "max_days_old" not in p


def test_search_raises_on_bad_key():
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=401, ok=False)
    with pytest.raises(ProviderError):
        AdzunaProvider("id", "bad", session=session).search(SearchQuery("python"))


def test_search_returns_jobs():
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=200, ok=True, json=lambda: {"results": [SAMPLE]})
    jobs = AdzunaProvider("id", "key", session=session).search(SearchQuery("python"))
    assert len(jobs) == 1 and jobs[0].company == "Zomato"


def test_search_network_error_does_not_leak_api_key():
    import requests
    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("Failed https://api.adzuna.com/?app_key=SUPER_SECRET_KEY")
    with pytest.raises(ProviderError) as exc_info:
        AdzunaProvider("my_id", "SUPER_SECRET_KEY", session=session).search(SearchQuery("python"))
    assert "SUPER_SECRET_KEY" not in str(exc_info.value)
