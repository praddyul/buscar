"""JSearch (RapidAPI): aggregates Google for Jobs, so it includes LinkedIn, Naukri, Indeed, etc. listings."""
from __future__ import annotations

from datetime import datetime

import requests

from jobpilot import config
from jobpilot.models import Job, SearchQuery
from jobpilot.providers.base import JobProvider, ProviderError

URL = "https://jsearch.p.rapidapi.com/search-v2"  # JSearch retired the old "/search" endpoint
HOST = "jsearch.p.rapidapi.com"


class JSearchProvider(JobProvider):
    name = "jsearch"

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None):
        self.api_key = api_key if api_key is not None else config.RAPIDAPI_KEY
        self.session = session or requests.Session()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def build_params(self, query: SearchQuery) -> dict:
        text = query.keywords
        if query.location:
            text += f" in {query.location}"
        params = {
            "query": text,
            "page": "1",
            "num_pages": "1" if query.num_results <= 10 else "2",
            "country": "in",
            "date_posted": "all" if query.date_posted == "any" else query.date_posted,
        }
        if query.remote_only:
            params["work_from_home"] = "true"
        return params

    def search(self, query: SearchQuery) -> list[Job]:
        if not self.is_configured():
            raise ProviderError("JSearch: RAPIDAPI_KEY is missing in .env")
        try:
            resp = self.session.get(
                URL,
                params=self.build_params(query),
                headers={"X-RapidAPI-Key": self.api_key, "X-RapidAPI-Host": HOST},
                timeout=30,
            )
        except requests.RequestException as e:
            raise ProviderError(f"JSearch: network error: {e}") from e

        if resp.status_code in (401, 403):
            raise ProviderError("JSearch: invalid API key or not subscribed to JSearch on RapidAPI")
        if resp.status_code == 429:
            raise ProviderError("JSearch: monthly/rate quota exceeded")
        if not resp.ok:
            raise ProviderError(f"JSearch: HTTP {resp.status_code}: {resp.text[:200]}")

        data = resp.json().get("data") or []
        items = data.get("jobs", []) if isinstance(data, dict) else data  # v2: {"data": {"jobs": [...]}}
        return [self.parse_job(item) for item in items][: query.num_results]

    @staticmethod
    def parse_job(item: dict) -> Job:
        city, state = item.get("job_city"), item.get("job_state")
        location = ", ".join(p for p in (city, state) if p) or item.get("job_country") or "India"
        posted = item.get("job_posted_at_datetime_utc")
        posted_dt = None
        if posted:
            try:
                posted_dt = datetime.fromisoformat(posted.replace("Z", "+00:00"))
            except ValueError:
                posted_dt = None
        return Job(
            id=f"jsearch:{item.get('job_id')}",
            title=item.get("job_title") or "Untitled",
            company=item.get("employer_name") or "Unknown",
            location=location,
            apply_url=item.get("job_apply_link") or "",
            source="jsearch",
            description=item.get("job_description") or "",
            posted_at=posted_dt,
            salary_min=item.get("job_min_salary"),
            salary_max=item.get("job_max_salary"),
            salary_currency=item.get("job_salary_currency"),
            is_remote=bool(item.get("job_is_remote")),
            employment_type=item.get("job_employment_type"),
            publisher=item.get("job_publisher"),
        )
