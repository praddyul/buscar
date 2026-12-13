"""Daily Email Job Alerts (Phase 6): saved searches, idempotent seen tracking, and SMTP delivery.

Key engineering concepts demonstrated here:
1. Idempotency: running `alerts.py` twice never sends duplicate jobs, because seen jobs are
   keyed by `(search_id, dedupe_key)` (surviving even if another board re-lists the same role).
2. Failure safety: jobs are marked "seen" ONLY AFTER SMTP delivery succeeds. If the network
   drops or SMTP auth fails, new jobs stay queued for the next run instead of being lost.
3. Multipart email (text/plain + text/html) with proper `html.escape()` against injection.
4. Dry-run mode: preview the exact email and job count without sending or mutating state.
"""
from __future__ import annotations

import html
import smtplib
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from typing import Callable, Iterator

from jobpilot import config
from jobpilot.llm import LLMError
from jobpilot.models import DatePosted, Job, SearchQuery
from jobpilot.resume import JobMatch, load_resume, score_jobs_against_resume
from jobpilot.search import SearchResult, search_jobs

VALID_ALERT_DATES: tuple[DatePosted, ...] = ("today", "3days", "week", "month", "any")


class AlertError(Exception):
    """Raised when SMTP settings are missing or email delivery fails."""


@dataclass
class SavedSearch:
    id: int
    name: str
    keywords: str
    location: str = ""
    remote_only: bool = False
    date_posted: DatePosted = "3days"
    min_match_score: int = 0
    enabled: bool = True
    last_run_at: float | None = None
    last_new_count: int = 0
    created_at: float = 0.0

    def to_query(self, num_results: int = 15) -> SearchQuery:
        return SearchQuery(
            keywords=self.keywords,
            location=self.location,
            remote_only=self.remote_only,
            date_posted=self.date_posted,
            num_results=num_results,
        )


@dataclass
class AlertRun:
    id: int
    ran_at: float
    searches_checked: int
    new_jobs_found: int
    email_sent: bool
    dry_run: bool
    summary: str = ""


@dataclass
class SearchAlertFindings:
    search: SavedSearch
    new_jobs: list[Job] = field(default_factory=list)
    matches: dict[str, JobMatch] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


@dataclass
class AlertBatchResult:
    findings: list[SearchAlertFindings] = field(default_factory=list)
    total_new_jobs: int = 0
    email_sent: bool = False
    dry_run: bool = False
    email_subject: str = ""
    email_text: str = ""
    email_html: str = ""
    errors: list[str] = field(default_factory=list)


# ---------- SQLite schema & connection ----------


@contextmanager
def _connect(db_path=None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_searches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                keywords TEXT NOT NULL,
                location TEXT NOT NULL DEFAULT '',
                remote_only INTEGER NOT NULL DEFAULT 0,
                date_posted TEXT NOT NULL DEFAULT '3days',
                min_match_score INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                last_run_at REAL,
                last_new_count INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS seen_alert_jobs (
                search_id INTEGER NOT NULL,
                job_id TEXT NOT NULL,
                dedupe_key TEXT NOT NULL,
                first_seen_at REAL NOT NULL,
                PRIMARY KEY (search_id, dedupe_key)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alert_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ran_at REAL NOT NULL,
                searches_checked INTEGER NOT NULL,
                new_jobs_found INTEGER NOT NULL,
                email_sent INTEGER NOT NULL,
                dry_run INTEGER NOT NULL,
                summary TEXT NOT NULL DEFAULT ''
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


def _row_to_search(row: sqlite3.Row) -> SavedSearch:
    raw_date = row["date_posted"]
    clean_date: DatePosted = raw_date if raw_date in VALID_ALERT_DATES else "3days"  # type: ignore[assignment]
    return SavedSearch(
        id=row["id"],
        name=row["name"],
        keywords=row["keywords"],
        location=row["location"],
        remote_only=bool(row["remote_only"]),
        date_posted=clean_date,
        min_match_score=int(row["min_match_score"] or 0),
        enabled=bool(row["enabled"]),
        last_run_at=row["last_run_at"],
        last_new_count=int(row["last_new_count"] or 0),
        created_at=row["created_at"],
    )


# ---------- Saved search CRUD ----------


def create_saved_search(
    name: str,
    keywords: str,
    *,
    location: str = "",
    remote_only: bool = False,
    date_posted: DatePosted = "3days",
    min_match_score: int = 0,
    db_path=None,
) -> SavedSearch:
    clean_kw = (keywords or "").strip()
    if not clean_kw:
        raise ValueError("Search keywords are required.")
    clean_name = (name or "").strip() or (
        f"{clean_kw} ({location.strip()})" if location.strip() else clean_kw
    )
    clean_date: DatePosted = date_posted if date_posted in VALID_ALERT_DATES else "3days"
    clean_min = max(0, min(100, int(min_match_score or 0)))

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO saved_searches
                (name, keywords, location, remote_only, date_posted, min_match_score, enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (clean_name, clean_kw, (location or "").strip(), int(bool(remote_only)), clean_date, clean_min, time.time()),
        )
        row = conn.execute("SELECT * FROM saved_searches WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _row_to_search(row)


def list_saved_searches(*, enabled_only: bool = False, db_path=None) -> list[SavedSearch]:
    sql = "SELECT * FROM saved_searches"
    if enabled_only:
        sql += " WHERE enabled = 1"
    sql += " ORDER BY created_at DESC"
    with _connect(db_path) as conn:
        rows = conn.execute(sql).fetchall()
    return [_row_to_search(r) for r in rows]


def toggle_saved_search(search_id: int, enabled: bool, db_path=None) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("UPDATE saved_searches SET enabled = ? WHERE id = ?", (int(bool(enabled)), search_id))
    return cur.rowcount > 0


def delete_saved_search(search_id: int, db_path=None) -> bool:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM seen_alert_jobs WHERE search_id = ?", (search_id,))
        cur = conn.execute("DELETE FROM saved_searches WHERE id = ?", (search_id,))
    return cur.rowcount > 0


def clear_seen_jobs(search_id: int | None = None, db_path=None) -> int:
    with _connect(db_path) as conn:
        if search_id is None:
            cur = conn.execute("DELETE FROM seen_alert_jobs")
        else:
            cur = conn.execute("DELETE FROM seen_alert_jobs WHERE search_id = ?", (search_id,))
    return cur.rowcount


def list_alert_runs(limit: int = 10, db_path=None) -> list[AlertRun]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM alert_runs ORDER BY ran_at DESC LIMIT ?", (max(1, int(limit)),)
        ).fetchall()
    return [
        AlertRun(
            id=r["id"],
            ran_at=r["ran_at"],
            searches_checked=r["searches_checked"],
            new_jobs_found=r["new_jobs_found"],
            email_sent=bool(r["email_sent"]),
            dry_run=bool(r["dry_run"]),
            summary=r["summary"],
        )
        for r in rows
    ]


def _seen_keys_for_search(search_id: int, db_path=None) -> set[str]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT dedupe_key FROM seen_alert_jobs WHERE search_id = ?", (search_id,)
        ).fetchall()
    return {r["dedupe_key"] for r in rows}


def _mark_seen(search_id: int, jobs: list[Job], db_path=None) -> None:
    if not jobs:
        return
    now = time.time()
    rows = [(search_id, j.id, j.dedupe_key, now) for j in jobs]
    with _connect(db_path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO seen_alert_jobs (search_id, job_id, dedupe_key, first_seen_at) VALUES (?, ?, ?, ?)",
            rows,
        )


def _record_search_run(search_id: int, new_count: int, db_path=None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE saved_searches SET last_run_at = ?, last_new_count = ? WHERE id = ?",
            (time.time(), new_count, search_id),
        )


def _record_alert_run(
    searches_checked: int,
    new_jobs_found: int,
    email_sent: bool,
    dry_run: bool,
    summary: str,
    db_path=None,
) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO alert_runs (ran_at, searches_checked, new_jobs_found, email_sent, dry_run, summary)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (time.time(), searches_checked, new_jobs_found, int(email_sent), int(dry_run), summary),
        )


# ---------- Email formatting & SMTP delivery ----------


def build_alert_email(findings: list[SearchAlertFindings]) -> tuple[str, str, str]:
    """Return (subject, plain_text_body, html_body) for all new jobs found."""
    active = [f for f in findings if f.new_jobs]
    total = sum(len(f.new_jobs) for f in active)
    today = datetime.now().strftime("%d %b")
    noun = "job" if total == 1 else "jobs"
    subject = f"[Buscar] {total} new {noun} matching your alerts ({today})"

    # Plain-text version (fallback for clients that block HTML)
    txt_lines = [f"Buscar Daily Job Alert — {total} new {noun} ({today})", ""]
    for f in active:
        txt_lines.append(f"=== {f.search.name} ({len(f.new_jobs)} new) ===")
        for idx, j in enumerate(f.new_jobs, 1):
            match = f.matches.get(j.id)
            score_str = f" [{match.score}% match]" if match else ""
            when = j.posted_at.strftime("%d %b") if j.posted_at else "recent"
            txt_lines.append(f"{idx}. {j.title} @ {j.company}{score_str}")
            txt_lines.append(f"   {j.location}{' (Remote)' if j.is_remote else ''} | {j.salary_text()} | {when}")
            if match and match.reason:
                txt_lines.append(f"   Why: {match.reason}")
            if j.apply_url:
                txt_lines.append(f"   Apply: {j.apply_url}")
        txt_lines.append("")

    # Styled HTML version
    sections_html: list[str] = []
    for f in active:
        cards: list[str] = []
        for j in f.new_jobs:
            match = f.matches.get(j.id)
            badge_html = ""
            reason_html = ""
            if match:
                bg = "#dcfce7" if match.score >= 80 else "#fef9c3" if match.score >= 60 else "#ffedd5"
                fg = "#166534" if match.score >= 80 else "#854d0e" if match.score >= 60 else "#9a3412"
                badge_html = (
                    f'<span style="display:inline-block;padding:2px 8px;border-radius:12px;'
                    f'background:{bg};color:{fg};font-size:12px;font-weight:600;margin-left:8px;">'
                    f"{match.score}% · {html.escape(match.verdict)}</span>"
                )
                if match.reason:
                    reason_html = (
                        f'<p style="margin:6px 0 0;color:#475569;font-size:13px;font-style:italic;">'
                        f"{html.escape(match.reason)}</p>"
                    )

            when = j.posted_at.strftime("%d %b") if j.posted_at else "Recent"
            via = f"{j.publisher} via {j.source}" if j.publisher else j.source
            remote_tag = " · Remote" if j.is_remote else ""
            apply_btn = (
                f'<a href="{html.escape(j.apply_url, quote=True)}" '
                f'style="display:inline-block;margin-top:10px;padding:7px 14px;background:#2563eb;'
                f'color:#ffffff;text-decoration:none;border-radius:6px;font-size:13px;font-weight:600;">'
                f"Apply now &rarr;</a>"
                if j.apply_url
                else ""
            )

            cards.append(
                f"""
                <div style="border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;margin-bottom:12px;background:#ffffff;">
                  <div style="font-size:15px;font-weight:700;color:#0f172a;">
                    {html.escape(j.title)}{badge_html}
                  </div>
                  <div style="margin-top:4px;font-size:13px;color:#334155;">
                    <strong>{html.escape(j.company)}</strong> &middot; {html.escape(j.location)}{remote_tag}
                    &middot; {html.escape(j.salary_text())} &middot; {html.escape(when)} &middot; {html.escape(via)}
                  </div>
                  {reason_html}
                  {apply_btn}
                </div>
                """
            )

        sections_html.append(
            f"""
            <h2 style="font-size:16px;color:#1e293b;margin:22px 0 10px;border-bottom:1px solid #e2e8f0;padding-bottom:6px;">
              {html.escape(f.search.name)} ({len(f.new_jobs)} new)
            </h2>
            {''.join(cards)}
            """
        )

    html_body = f"""<!doctype html>
<html>
  <body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#f8fafc;padding:24px;color:#0f172a;">
    <div style="max-width:640px;margin:0 auto;">
      <h1 style="font-size:20px;margin:0 0 4px;">🧭 Buscar Daily Job Alert</h1>
      <p style="margin:0 0 18px;color:#64748b;font-size:14px;">
        Found <strong>{total} new {noun}</strong> across {len(active)} saved alert(s) on {html.escape(today)}.
      </p>
      {''.join(sections_html)}
      <p style="margin-top:24px;font-size:12px;color:#94a3b8;">
        Sent by Buscar. You only receive each job once — repeat runs never send duplicates.
      </p>
    </div>
  </body>
</html>"""

    return subject, "\n".join(txt_lines), html_body


def send_email(
    subject: str,
    plain_text: str,
    html_body: str,
    *,
    to_email: str | None = None,
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    smtp_user: str | None = None,
    smtp_password: str | None = None,
) -> None:
    """Send a multipart plain+HTML email via SMTP (STARTTLS on 587 or SSL on 465)."""
    host = smtp_host if smtp_host is not None else config.SMTP_HOST
    port = smtp_port if smtp_port is not None else config.SMTP_PORT
    user = smtp_user if smtp_user is not None else config.SMTP_USER
    password = smtp_password if smtp_password is not None else config.SMTP_PASSWORD
    recipient = to_email if to_email is not None else (config.ALERT_TO_EMAIL or user)

    if not (host and user and password and recipient):
        raise AlertError(
            "Email alerts are not configured. Set SMTP_USER, SMTP_PASSWORD (Gmail App Password), "
            "and ALERT_TO_EMAIL in .env."
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"Buscar Alerts <{user}>"
    msg["To"] = recipient
    msg.set_content(plain_text)
    msg.add_alternative(html_body, subtype="html")

    try:
        if int(port) == 465:
            with smtplib.SMTP_SSL(host, int(port), timeout=25) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, int(port), timeout=25) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(user, password)
                server.send_message(msg)
    except smtplib.SMTPAuthenticationError as e:
        raise AlertError(
            "SMTP login failed. For Gmail, enable 2-Step Verification and create a 16-character "
            "App Password (do not use your regular Gmail password)."
        ) from e
    except Exception as e:
        raise AlertError(f"Failed to send email via {host}:{port}: {e}") from e


def send_test_email(db_path=None) -> str:
    """Send a short test email to verify SMTP credentials work."""
    recipient = config.ALERT_TO_EMAIL or config.SMTP_USER
    subject = "[Buscar] Test alert email — setup working!"
    plain = (
        "Success! Your Buscar daily job alerts email settings are working.\n\n"
        "You will now receive new matching jobs directly in this inbox."
    )
    html_body = (
        "<html><body style='font-family:sans-serif;padding:20px;'>"
        "<h2>🧭 Buscar Email Alerts Ready!</h2>"
        "<p>Your SMTP configuration is working. New matching jobs from your saved searches "
        "will arrive right here — never duplicated.</p></body></html>"
    )
    send_email(subject, plain, html_body, to_email=recipient)
    return recipient


# ---------- Main alert runner ----------


def run_alerts(
    *,
    dry_run: bool = False,
    use_cache: bool = False,
    db_path=None,
    search_fn: Callable[..., SearchResult] = search_jobs,
    score_fn: Callable[..., tuple[dict[str, JobMatch], str]] = score_jobs_against_resume,
    send_fn: Callable[[str, str, str], None] = send_email,
) -> AlertBatchResult:
    """Run all enabled saved searches, filter to unseen jobs, score if resume exists, and email."""
    searches = list_saved_searches(enabled_only=True, db_path=db_path)
    result = AlertBatchResult(dry_run=dry_run)
    if not searches:
        _record_alert_run(0, 0, False, dry_run, "No enabled saved searches", db_path=db_path)
        return result

    resume = load_resume(db_path=db_path)
    unseen_raw_by_search: dict[int, list[Job]] = {}

    for s in searches:
        search_res = search_fn(s.to_query(), use_cache=use_cache, db_path=db_path)
        seen_keys = _seen_keys_for_search(s.id, db_path=db_path)
        unseen = [j for j in search_res.jobs if j.dedupe_key not in seen_keys]
        unseen_raw_by_search[s.id] = unseen

        matches: dict[str, JobMatch] = {}
        filtered = list(unseen)

        if unseen and resume is not None:
            try:
                matches, _ = score_fn(unseen, resume, use_cache=True, db_path=db_path)
                if s.min_match_score > 0:
                    filtered = [
                        j for j in unseen if (j.id in matches and matches[j.id].score >= s.min_match_score)
                    ]
                filtered.sort(key=lambda j: matches[j.id].score if j.id in matches else -1, reverse=True)
            except LLMError as e:
                result.errors.append(f"{s.name}: resume scoring skipped ({e})")

        finding = SearchAlertFindings(
            search=s,
            new_jobs=filtered,
            matches=matches,
            errors={k: v for k, v in search_res.errors.items() if v != "not implemented yet"},
        )
        result.findings.append(finding)
        result.total_new_jobs += len(filtered)

    if result.total_new_jobs == 0:
        if not dry_run:
            for f in result.findings:
                # Mark jobs filtered out by min_match_score as seen so they aren't re-scored daily
                _mark_seen(f.search.id, unseen_raw_by_search.get(f.search.id, []), db_path=db_path)
                _record_search_run(f.search.id, 0, db_path=db_path)
        _record_alert_run(len(searches), 0, False, dry_run, "No new matching jobs", db_path=db_path)
        return result

    subject, plain_text, html_body = build_alert_email(result.findings)
    result.email_subject = subject
    result.email_text = plain_text
    result.email_html = html_body

    if dry_run:
        _record_alert_run(
            len(searches),
            result.total_new_jobs,
            False,
            True,
            f"Dry run: {result.total_new_jobs} new jobs previewed",
            db_path=db_path,
        )
        return result

    # Send FIRST; only mark jobs seen if email delivery succeeds (prevents losing alerts on error)
    send_fn(subject, plain_text, html_body)
    result.email_sent = True

    for f in result.findings:
        _mark_seen(f.search.id, unseen_raw_by_search.get(f.search.id, []), db_path=db_path)
        _record_search_run(f.search.id, len(f.new_jobs), db_path=db_path)

    _record_alert_run(
        len(searches),
        result.total_new_jobs,
        True,
        False,
        f"Sent {result.total_new_jobs} new jobs",
        db_path=db_path,
    )
    return result
