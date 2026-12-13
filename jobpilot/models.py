"""Common data models.

Why: every job API returns a different JSON shape. We convert all of them into ONE
`Job` format (the "adapter pattern"), so the rest of the app never cares where a job came from.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Literal

DatePosted = Literal["any", "today", "3days", "week", "month"]


@dataclass
class SearchQuery:
    keywords: str
    location: str = ""
    remote_only: bool = False
    date_posted: DatePosted = "any"
    num_results: int = 20

    def cache_key(self) -> str:
        return f"{self.keywords.lower().strip()}|{self.location.lower().strip()}|{self.remote_only}|{self.date_posted}|{self.num_results}"


@dataclass
class Job:
    id: str
    title: str
    company: str
    location: str
    apply_url: str
    source: str  # which provider found it, e.g. "jsearch" / "adzuna"
    description: str = ""
    posted_at: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    is_remote: bool = False
    employment_type: str | None = None
    publisher: str | None = None  # original site, e.g. "LinkedIn", "Naukri"
    also_on: list[str] = field(default_factory=list)  # other sources that had the same job

    @property
    def dedupe_key(self) -> str:
        """Same title + same company = same job, even if two APIs list it."""
        return f"{_normalize(self.title)}|{_normalize(self.company)}"

    def salary_text(self) -> str:
        if not (self.salary_min or self.salary_max):
            return "Not disclosed"
        cur = self.salary_currency or "INR"
        lo = f"{self.salary_min:,.0f}" if self.salary_min else "?"
        hi = f"{self.salary_max:,.0f}" if self.salary_max else "?"
        return f"{cur} {lo} – {hi}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["posted_at"] = self.posted_at.isoformat() if self.posted_at else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        d = dict(d)
        if d.get("posted_at"):
            d["posted_at"] = datetime.fromisoformat(d["posted_at"])
        return cls(**d)


_NOISE = re.compile(r"\b(pvt|private|ltd|limited|inc|llp|technologies|solutions|india)\b")


def _normalize(text: str) -> str:
    text = (text or "").lower()
    text = _NOISE.sub(" ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())
