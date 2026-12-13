"""Search across all providers at once, merge, dedupe, and cache.

Run from terminal:
    python -m jobpilot.search "python developer" --location Hyderabad --date week
"""
from __future__ import annotations

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator

from jobpilot import config
from jobpilot.models import Job, SearchQuery
from jobpilot.providers import JobProvider, ProviderError, all_providers

CACHE_TTL_SECONDS = 6 * 60 * 60  # 6 hours: saves your free API quota


@dataclass
class SearchResult:
    jobs: list[Job]
    errors: dict[str, str] = field(default_factory=dict)  # provider name -> error message
    sources_used: list[str] = field(default_factory=list)
    from_cache: bool = False


# ---------- cache (SQLite) ----------

@contextmanager
def _cache_conn(db_path=None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path or config.DB_PATH)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS search_cache (key TEXT PRIMARY KEY, created REAL, payload TEXT)"
        )
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _cache_get(key: str, db_path=None) -> list[Job] | None:
    with _cache_conn(db_path) as conn:
        row = conn.execute("SELECT created, payload FROM search_cache WHERE key=?", (key,)).fetchone()
    if not row or time.time() - row[0] > CACHE_TTL_SECONDS:
        return None
    return [Job.from_dict(d) for d in json.loads(row[1])]


def _cache_put(key: str, jobs: list[Job], db_path=None) -> None:
    payload = json.dumps([j.to_dict() for j in jobs])
    with _cache_conn(db_path) as conn:
        conn.execute("REPLACE INTO search_cache VALUES (?, ?, ?)", (key, time.time(), payload))


# ---------- core logic ----------

def dedupe(jobs: list[Job]) -> list[Job]:
    """Keep the first copy of each job; remember which other sources also had it."""
    seen: dict[str, Job] = {}
    for job in jobs:
        key = job.dedupe_key
        if key in seen:
            keeper = seen[key]
            if job.source != keeper.source and job.source not in keeper.also_on:
                keeper.also_on.append(job.source)
            # fill in missing info from the duplicate
            if not keeper.salary_min and job.salary_min:
                keeper.salary_min, keeper.salary_max = job.salary_min, job.salary_max
                keeper.salary_currency = job.salary_currency
            if len(job.description) > len(keeper.description):
                keeper.description = job.description
        else:
            seen[key] = job
    return list(seen.values())


def _sort_key(job: Job) -> float:
    if job.posted_at is None:
        return 0.0
    dt = job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def search_jobs(
    query: SearchQuery,
    providers: list[JobProvider] | None = None,
    use_cache: bool = True,
    db_path=None,
) -> SearchResult:
    providers = providers if providers is not None else all_providers()
    key = query.cache_key()

    if use_cache and (cached := _cache_get(key, db_path)) is not None:
        return SearchResult(jobs=cached, from_cache=True, sources_used=["cache"])

    active = [p for p in providers if p.is_configured()]
    errors = {p.name: "not configured (missing API key)" for p in providers if not p.is_configured()}

    def run(p: JobProvider) -> tuple[str, list[Job] | None, str | None]:
        try:
            return p.name, p.search(query), None
        except ProviderError as e:
            return p.name, None, str(e)
        except NotImplementedError:
            return p.name, None, "not implemented yet"
        except Exception as e:  # never let one broken source crash the whole search
            return p.name, None, f"unexpected error: {e!r}"

    all_jobs: list[Job] = []
    used: list[str] = []
    # Parallel: total time = slowest provider, not the sum of all of them
    with ThreadPoolExecutor(max_workers=max(1, len(active))) as pool:
        for name, jobs, err in pool.map(run, active):
            if err:
                errors[name] = err
            else:
                used.append(name)
                all_jobs.extend(jobs or [])

    jobs = sorted(dedupe(all_jobs), key=_sort_key, reverse=True)[: query.num_results]
    if use_cache and used:  # only cache if at least one source worked
        _cache_put(key, jobs, db_path)
    return SearchResult(jobs=jobs, errors=errors, sources_used=used)


# ---------- CLI ----------

def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Search jobs across all sources")
    ap.add_argument("keywords")
    ap.add_argument("--location", default="")
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--date", default="any", choices=["any", "today", "3days", "week", "month"])
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    q = SearchQuery(a.keywords, a.location, a.remote, a.date, a.n)
    res = search_jobs(q, use_cache=not a.no_cache)

    print(f"\nSources: {', '.join(res.sources_used) or 'none'}" + ("  (cached)" if res.from_cache else ""))
    for name, err in res.errors.items():
        print(f"  ! {name}: {err}")
    print(f"Found {len(res.jobs)} jobs\n")
    for i, j in enumerate(res.jobs, 1):
        when = j.posted_at.strftime("%d %b") if j.posted_at else "?"
        extra = f" (also on {', '.join(j.also_on)})" if j.also_on else ""
        via = f"{j.publisher} via {j.source}" if j.publisher else j.source
        print(f"{i:>2}. {j.title} @ {j.company}  [{j.location}]  {when}  {via}{extra}")
        print(f"    {j.salary_text()} | {j.apply_url[:90]}")


if __name__ == "__main__":
    _main()
