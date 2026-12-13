"""Central SQLite helper and Application Tracker CRUD (Phase 5).

Key engineering concepts demonstrated here:
1. Context-managed DB connections: commits on success, rolls back on error, and ALWAYS
   closes the handle (critical on Windows to avoid file locks).
2. Schema design with constraints: PRIMARY KEY prevents duplicate tracked jobs,
   and status validation enforces clean pipeline stages.
3. Clean CRUD layer: UI pages never write raw SQL — they call typed Python functions
   returning `TrackedApplication` dataclasses, making everything easy to test.
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date
from typing import Iterator

from jobpilot import config
from jobpilot.models import Job

APPLICATION_STATUSES: tuple[str, ...] = (
    "Saved",
    "Applied",
    "Interview",
    "Offer",
    "Rejected",
    "Ghosted",
)

STATUS_ICONS: dict[str, str] = {
    "Saved": "🔖",
    "Applied": "📤",
    "Interview": "🎯",
    "Offer": "🎉",
    "Rejected": "❌",
    "Ghosted": "👻",
}


@dataclass
class TrackedApplication:
    job_id: str
    title: str
    company: str
    location: str = ""
    apply_url: str = ""
    source: str = "manual"
    salary: str = "Not disclosed"
    match_score: int | None = None
    status: str = "Saved"
    applied_date: str = ""
    next_step: str = ""
    notes: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_status(status: str) -> str:
    clean = (status or "").strip()
    if clean not in APPLICATION_STATUSES:
        raise ValueError(
            f"Invalid status {status!r}. Must be one of: {', '.join(APPLICATION_STATUSES)}"
        )
    return clean


@contextmanager
def connect(db_path=None) -> Iterator[sqlite3.Connection]:
    """Open SQLite with Row factory, commit/rollback automatically, and always close."""
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                job_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                location TEXT NOT NULL DEFAULT '',
                apply_url TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'manual',
                salary TEXT NOT NULL DEFAULT 'Not disclosed',
                match_score INTEGER,
                status TEXT NOT NULL DEFAULT 'Saved',
                applied_date TEXT NOT NULL DEFAULT '',
                next_step TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _row_to_app(row: sqlite3.Row) -> TrackedApplication:
    return TrackedApplication(
        job_id=row["job_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"],
        apply_url=row["apply_url"],
        source=row["source"],
        salary=row["salary"],
        match_score=row["match_score"],
        status=row["status"],
        applied_date=row["applied_date"],
        next_step=row["next_step"],
        notes=row["notes"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def get_application(job_id: str, db_path=None) -> TrackedApplication | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM applications WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_app(row) if row else None


def save_application(
    job: Job,
    *,
    status: str = "Saved",
    match_score: int | None = None,
    notes: str = "",
    db_path=None,
) -> TrackedApplication:
    """Save a Job from search results into the tracker (upserts cleanly if already saved)."""
    clean_status = _validate_status(status)
    now = time.time()
    source_label = f"{job.publisher} via {job.source}" if job.publisher else job.source

    with connect(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM applications WHERE job_id = ?", (job.id,)
        ).fetchone()

        if existing:
            applied_date = existing["applied_date"]
            if clean_status == "Applied" and not applied_date:
                applied_date = date.today().isoformat()
            final_score = match_score if match_score is not None else existing["match_score"]
            final_notes = notes if notes else existing["notes"]
            conn.execute(
                """
                UPDATE applications
                SET status = ?, match_score = ?, applied_date = ?, notes = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (clean_status, final_score, applied_date, final_notes, now, job.id),
            )
        else:
            applied_date = date.today().isoformat() if clean_status == "Applied" else ""
            conn.execute(
                """
                INSERT INTO applications (
                    job_id, title, company, location, apply_url, source, salary,
                    match_score, status, applied_date, next_step, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.title,
                    job.company,
                    job.location,
                    job.apply_url,
                    source_label,
                    job.salary_text(),
                    match_score,
                    clean_status,
                    applied_date,
                    "",
                    notes.strip(),
                    now,
                    now,
                ),
            )

        row = conn.execute("SELECT * FROM applications WHERE job_id = ?", (job.id,)).fetchone()
    return _row_to_app(row)


def add_manual_application(
    title: str,
    company: str,
    *,
    location: str = "",
    apply_url: str = "",
    salary: str = "Not disclosed",
    status: str = "Saved",
    applied_date: str = "",
    next_step: str = "",
    notes: str = "",
    db_path=None,
) -> TrackedApplication:
    """Add a job found outside Buscar (referrals, campus placements, company portals)."""
    clean_title = (title or "").strip()
    clean_company = (company or "").strip()
    if not clean_title or not clean_company:
        raise ValueError("Both job title and company name are required.")

    clean_status = _validate_status(status)
    clean_applied = (applied_date or "").strip()
    if clean_status == "Applied" and not clean_applied:
        clean_applied = date.today().isoformat()

    job_id = f"manual:{uuid.uuid4().hex[:12]}"
    now = time.time()

    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO applications (
                job_id, title, company, location, apply_url, source, salary,
                match_score, status, applied_date, next_step, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                clean_title,
                clean_company,
                (location or "").strip(),
                (apply_url or "").strip(),
                "manual",
                (salary or "Not disclosed").strip() or "Not disclosed",
                None,
                clean_status,
                clean_applied,
                (next_step or "").strip(),
                (notes or "").strip(),
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM applications WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_app(row)


def list_applications(
    *,
    status: str | None = None,
    search: str = "",
    db_path=None,
) -> list[TrackedApplication]:
    """Return tracked applications filtered by optional status and search substring."""
    clauses: list[str] = []
    params: list[object] = []

    if status and status != "All":
        clauses.append("status = ?")
        params.append(_validate_status(status))

    q = (search or "").strip().lower()
    if q:
        clauses.append(
            "(LOWER(title) LIKE ? OR LOWER(company) LIKE ? OR LOWER(location) LIKE ? OR LOWER(notes) LIKE ?)"
        )
        like = f"%{q}%"
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM applications {where_sql} ORDER BY updated_at DESC, created_at DESC"

    with connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_app(r) for r in rows]


def update_application(
    job_id: str,
    *,
    status: str | None = None,
    applied_date: str | None = None,
    next_step: str | None = None,
    notes: str | None = None,
    salary: str | None = None,
    db_path=None,
) -> TrackedApplication | None:
    """Update mutable fields on a tracked application. Returns None if not found."""
    with connect(db_path) as conn:
        existing = conn.execute("SELECT * FROM applications WHERE job_id = ?", (job_id,)).fetchone()
        if not existing:
            return None

        new_status = _validate_status(status) if status is not None else existing["status"]
        new_applied = applied_date.strip() if applied_date is not None else existing["applied_date"]
        if new_status == "Applied" and not new_applied:
            new_applied = date.today().isoformat()
        new_next = next_step.strip() if next_step is not None else existing["next_step"]
        new_notes = notes.strip() if notes is not None else existing["notes"]
        new_salary = salary.strip() if salary is not None else existing["salary"]

        conn.execute(
            """
            UPDATE applications
            SET status = ?, applied_date = ?, next_step = ?, notes = ?, salary = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (new_status, new_applied, new_next, new_notes, new_salary, time.time(), job_id),
        )
        row = conn.execute("SELECT * FROM applications WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_app(row)


def delete_application(job_id: str, db_path=None) -> bool:
    """Delete an application by job_id. Returns True if a row was deleted."""
    with connect(db_path) as conn:
        cur = conn.execute("DELETE FROM applications WHERE job_id = ?", (job_id,))
    return cur.rowcount > 0


def get_tracked_status_map(db_path=None) -> dict[str, str]:
    """Lightweight {job_id: status} lookup so search cards can show tracked badges quickly."""
    with connect(db_path) as conn:
        rows = conn.execute("SELECT job_id, status FROM applications").fetchall()
    return {r["job_id"]: r["status"] for r in rows}


def application_stats(db_path=None) -> dict[str, int]:
    """Return counts per status plus 'total'."""
    stats = {s: 0 for s in APPLICATION_STATUSES}
    with connect(db_path) as conn:
        rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status").fetchall()
    total = 0
    for r in rows:
        if r["status"] in stats:
            stats[r["status"]] = r["cnt"]
        total += r["cnt"]
    stats["total"] = total
    return stats
