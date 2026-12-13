"""Adzuna: job search API with good India coverage.

API docs: https://developer.adzuna.com/docs/search
Endpoint:  GET https://api.adzuna.com/v1/api/jobs/in/search/1
"""
from __future__ import annotations

from datetime import datetime

import requests

from jobpilot import config
from jobpilot.models import Job, SearchQuery
from jobpilot.providers.base import JobProvider, ProviderError

URL = "https://api.adzuna.com/v1/api/jobs/in/search/1"

# Map our date filter to Adzuna's `max_days_old` (None = don't send the param)
MAX_DAYS = {"any": None, "today": 1, "3days": 3, "week": 7, "month": 30}


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class AdzunaProvider(JobProvider):
    name = "adzuna"

    def __init__(
        self,
        app_id: str | None = None,
        app_key: str | None = None,
        session: requests.Session | None = None,
    ):
        self.app_id = app_id if app_id is not None else config.ADZUNA_APP_ID
        self.app_key = app_key if app_key is not None else config.ADZUNA_APP_KEY
        self.session = session or requests.Session()

    def is_configured(self) -> bool:
        return bool(self.app_id and self.app_key)

    def build_params(self, query: SearchQuery) -> dict:
        what = query.keywords.strip()
        if query.remote_only and "remote" not in what.lower():
            what = f"{what} remote"

        params: dict[str, object] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": what,
            "results_per_page": query.num_results,
            "content-type": "application/json",
        }
        if query.location:
            params["where"] = query.location.strip()
        max_days = MAX_DAYS.get(query.date_posted)
        if max_days is not None:
            params["max_days_old"] = max_days
        return params

    def search(self, query: SearchQuery) -> list[Job]:
        if not self.is_configured():
            raise ProviderError("Adzuna: ADZUNA_APP_ID / ADZUNA_APP_KEY missing in .env")
        try:
            resp = self.session.get(URL, params=self.build_params(query), timeout=30)
        except requests.RequestException as e:
            # Never echo the full URL/exception string because Adzuna passes app_key in query params
            raise ProviderError(f"Adzuna: network error ({type(e).__name__})") from None

        if resp.status_code in (401, 403):
            raise ProviderError("Adzuna: invalid ADZUNA_APP_ID or ADZUNA_APP_KEY")
        if resp.status_code == 429:
            raise ProviderError("Adzuna: rate/daily quota exceeded")
        if not resp.ok:
            raise ProviderError(f"Adzuna: HTTP {resp.status_code}: {resp.text[:200]}")

        items = resp.json().get("results") or []
        return [self.parse_job(item) for item in items][: query.num_results]

    @staticmethod
    def parse_job(item: dict) -> Job:
        company_obj = item.get("company") or {}
        location_obj = item.get("location") or {}
        title = item.get("title") or "Untitled"
        company = (
            company_obj.get("display_name") if isinstance(company_obj, dict) else str(company_obj)
        ) or "Unknown"
        location = (
            location_obj.get("display_name") if isinstance(location_obj, dict) else str(location_obj)
        ) or "India"

        sal_min = item.get("salary_min")
        sal_max = item.get("salary_max")
        has_salary = sal_min is not None or sal_max is not None
        desc = item.get("description") or ""
        is_remote = "remote" in title.lower() or "remote" in location.lower()

        return Job(
            id=f"adzuna:{item.get('id')}",
            title=title,
            company=company,
            location=location,
            apply_url=item.get("redirect_url") or "",
            source="adzuna",
            description=desc,
            posted_at=_parse_iso(item.get("created")),
            salary_min=sal_min,
            salary_max=sal_max,
            salary_currency="INR" if has_salary else None,
            is_remote=is_remote,
            employment_type=item.get("contract_time"),
            publisher="Adzuna",
        )
