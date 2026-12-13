"""Tests for Phase 6: Daily Email Alerts (CRUD, idempotency, rollback safety, HTML escaping, scoring)."""
from datetime import datetime, timezone

import pytest

from jobpilot.alerts import (
    AlertError,
    build_alert_email,
    clear_seen_jobs,
    create_saved_search,
    delete_saved_search,
    list_alert_runs,
    list_saved_searches,
    run_alerts,
    toggle_saved_search,
)
from jobpilot.models import Job
from jobpilot.resume import JobMatch, ResumeProfile, save_resume
from jobpilot.search import SearchResult


def _job(jid: str, title: str, company: str, source: str = "jsearch") -> Job:
    return Job(
        id=jid,
        title=title,
        company=company,
        location="Hyderabad, Telangana",
        apply_url=f"https://example.com/{jid}",
        source=source,
        publisher="LinkedIn",
        is_remote=True,
        posted_at=datetime(2026, 12, 13, tzinfo=timezone.utc),
    )


def test_saved_search_crud(tmp_path):
    db = tmp_path / "alerts.db"
    s = create_saved_search("Remote React", "React fresher", remote_only=True, date_posted="3days", db_path=db)
    assert s.name == "Remote React"
    assert s.enabled is True
    assert len(list_saved_searches(db_path=db)) == 1

    toggle_saved_search(s.id, False, db_path=db)
    assert list_saved_searches(enabled_only=True, db_path=db) == []

    assert delete_saved_search(s.id, db_path=db) is True
    assert list_saved_searches(db_path=db) == []


def test_run_alerts_is_idempotent_and_dedupes_across_sources(tmp_path):
    db = tmp_path / "alerts.db"
    s = create_saved_search("React Alert", "React developer", db_path=db)

    # First run returns job from jsearch; second run returns SAME role from adzuna + 1 new job
    batches = iter(
        [
            SearchResult(jobs=[_job("jsearch:1", "React Developer", "Swiggy Ltd", "jsearch")], sources_used=["jsearch"]),
            SearchResult(
                jobs=[
                    _job("adzuna:99", "react developer", "Swiggy", "adzuna"),  # same dedupe_key!
                    _job("jsearch:2", "Next.js Engineer", "Razorpay", "jsearch"),
                ],
                sources_used=["jsearch", "adzuna"],
            ),
        ]
    )
    sent_emails = []

    def fake_send(subject, plain, html_body):
        sent_emails.append((subject, plain, html_body))

    # Run 1: 1 new job emailed
    r1 = run_alerts(db_path=db, search_fn=lambda *a, **kw: next(batches), send_fn=fake_send)
    assert r1.email_sent is True
    assert r1.total_new_jobs == 1
    assert "Swiggy" in sent_emails[0][1]

    # Run 2: Swiggy duplicate from Adzuna is skipped; only Razorpay is emailed!
    r2 = run_alerts(db_path=db, search_fn=lambda *a, **kw: next(batches), send_fn=fake_send)
    assert r2.email_sent is True
    assert r2.total_new_jobs == 1
    assert "Razorpay" in sent_emails[1][1]
    assert "Swiggy" not in sent_emails[1][1]

    # Run 3 with same Razorpay job: 0 new jobs, 0 emails sent
    r3 = run_alerts(
        db_path=db,
        search_fn=lambda *a, **kw: SearchResult(jobs=[_job("jsearch:2", "Next.js Engineer", "Razorpay")], sources_used=["jsearch"]),
        send_fn=fake_send,
    )
    assert r3.email_sent is False
    assert r3.total_new_jobs == 0
    assert len(sent_emails) == 2
    assert len(list_alert_runs(db_path=db)) == 3

    # Clearing seen jobs lets it surface again
    assert clear_seen_jobs(s.id, db_path=db) == 2


def test_smtp_failure_does_not_mark_jobs_seen(tmp_path):
    db = tmp_path / "alerts.db"
    create_saved_search("Python Alert", "Python", db_path=db)
    jobs = [_job("jsearch:7", "Python Developer", "Zoho")]

    def failing_send(subject, plain, html_body):
        raise AlertError("SMTP login failed")

    with pytest.raises(AlertError):
        run_alerts(db_path=db, search_fn=lambda *a, **kw: SearchResult(jobs=jobs), send_fn=failing_send)

    # Next run succeeds -> the job was NOT lost!
    sent = []
    res = run_alerts(
        db_path=db,
        search_fn=lambda *a, **kw: SearchResult(jobs=jobs),
        send_fn=lambda subj, txt, h: sent.append(subj),
    )
    assert res.email_sent is True
    assert res.total_new_jobs == 1
    assert len(sent) == 1


def test_dry_run_and_min_match_score_and_html_escaping(tmp_path):
    db = tmp_path / "alerts.db"
    prof = ResumeProfile(headline="React Fresher", skills=["React"], summary="Frontend dev")
    save_resume("React developer resume text " * 5, prof, db_path=db)
    create_saved_search("Filtered Alert", "React", min_match_score=70, db_path=db)

    jobs = [
        _job("j1", "React <script>alert(1)</script> Dev", "Acme"),
        _job("j2", "Senior Java Architect", "OldCorp"),
    ]

    def fake_score(pending, resume, **kw):
        return (
            {
                "j1": JobMatch(job_id="j1", score=88, verdict="Strong Match", reason="Matches React"),
                "j2": JobMatch(job_id="j2", score=25, verdict="Low Match", reason="Wrong stack"),
            },
            "gemini-3.5-flash",
        )

    sent = []
    dry = run_alerts(
        dry_run=True,
        db_path=db,
        search_fn=lambda *a, **kw: SearchResult(jobs=jobs),
        score_fn=fake_score,
        send_fn=lambda *a: sent.append(a),
    )
    assert dry.dry_run is True
    assert dry.email_sent is False
    assert sent == []
    assert dry.total_new_jobs == 1
    assert "<script>" not in dry.email_html
    assert "&lt;script&gt;" in dry.email_html
    assert "88%" in dry.email_html

    # Dry run did NOT mark j1 seen, so a live run right after still sends j1
    live = run_alerts(
        dry_run=False,
        db_path=db,
        search_fn=lambda *a, **kw: SearchResult(jobs=jobs),
        score_fn=fake_score,
        send_fn=lambda *a: sent.append(a),
    )
    assert live.email_sent is True
    assert live.total_new_jobs == 1
    assert len(sent) == 1
