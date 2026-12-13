"""Tests for the search engine. No real API calls: we use fake providers.

Why: tests that hit real APIs are slow, flaky, and burn your quota.
"""
from datetime import datetime, timezone

from jobpilot.models import Job, SearchQuery
from jobpilot.providers.base import JobProvider, ProviderError
from jobpilot.search import dedupe, search_jobs


def make_job(title, company, source="a", day=1, **kw):
    return Job(
        id=f"{source}:{title}:{company}", title=title, company=company, location="Hyderabad",
        apply_url="https://x", source=source,
        posted_at=datetime(2026, 12, day, tzinfo=timezone.utc), **kw,
    )


class FakeProvider(JobProvider):
    def __init__(self, name, jobs=None, error=None, configured=True):
        self.name, self._jobs, self._error, self._configured = name, jobs or [], error, configured
        self.calls = 0

    def is_configured(self):
        return self._configured

    def search(self, query):
        self.calls += 1
        if self._error:
            raise self._error
        return list(self._jobs)


def test_dedupe_merges_same_job_from_two_sources():
    a = make_job("Python Developer", "Infosys Ltd", source="jsearch")
    b = make_job("python developer", "Infosys", source="adzuna", salary_min=600000, salary_max=900000)
    out = dedupe([a, b])
    assert len(out) == 1
    assert out[0].also_on == ["adzuna"]
    assert out[0].salary_min == 600000  # filled in from the duplicate


def test_dedupe_keeps_different_jobs():
    out = dedupe([make_job("Python Developer", "TCS"), make_job("Java Developer", "TCS")])
    assert len(out) == 2


def test_search_merges_sorts_newest_first(tmp_path):
    p1 = FakeProvider("p1", [make_job("Old Job", "A", "p1", day=1)])
    p2 = FakeProvider("p2", [make_job("New Job", "B", "p2", day=9)])
    res = search_jobs(SearchQuery("dev"), providers=[p1, p2], db_path=tmp_path / "t.db")
    assert [j.title for j in res.jobs] == ["New Job", "Old Job"]
    assert sorted(res.sources_used) == ["p1", "p2"]


def test_one_failing_provider_does_not_break_search(tmp_path):
    ok = FakeProvider("ok", [make_job("Dev", "A", "ok")])
    bad = FakeProvider("bad", error=ProviderError("quota exceeded"))
    off = FakeProvider("off", configured=False)
    res = search_jobs(SearchQuery("dev"), providers=[ok, bad, off], db_path=tmp_path / "t.db")
    assert len(res.jobs) == 1
    assert res.errors["bad"] == "quota exceeded"
    assert "not configured" in res.errors["off"]


def test_cache_avoids_second_api_call(tmp_path):
    p = FakeProvider("p", [make_job("Dev", "A", "p")])
    db = tmp_path / "t.db"
    search_jobs(SearchQuery("dev"), providers=[p], db_path=db)
    res2 = search_jobs(SearchQuery("dev"), providers=[p], db_path=db)
    assert p.calls == 1
    assert res2.from_cache and res2.jobs[0].title == "Dev"
