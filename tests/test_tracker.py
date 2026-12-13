"""Tests for Phase 5: SQLite Application Tracker CRUD."""
from datetime import date

import pytest

from jobpilot.db import (
    add_manual_application,
    application_stats,
    delete_application,
    get_application,
    get_tracked_status_map,
    list_applications,
    save_application,
    update_application,
)
from jobpilot.models import Job


def _sample_job(jid="jsearch:101", title="React Developer", company="Swiggy"):
    return Job(
        id=jid,
        title=title,
        company=company,
        location="Bengaluru, Karnataka",
        apply_url="https://careers.swiggy.com/101",
        source="jsearch",
        publisher="LinkedIn",
        salary_min=800000,
        salary_max=1200000,
        salary_currency="INR",
    )


def test_save_and_upsert_preserves_notes_and_autofills_applied_date(tmp_path):
    db = tmp_path / "tracker.db"
    job = _sample_job()

    saved = save_application(job, status="Saved", match_score=87, notes="Good fit", db_path=db)
    assert saved.status == "Saved"
    assert saved.match_score == 87
    assert saved.applied_date == ""
    assert saved.source == "LinkedIn via jsearch"

    # Transitioning to Applied via upsert preserves notes & match_score and sets applied_date
    applied = save_application(job, status="Applied", db_path=db)
    assert applied.status == "Applied"
    assert applied.applied_date == date.today().isoformat()
    assert applied.match_score == 87
    assert applied.notes == "Good fit"


def test_manual_add_filter_search_update_delete(tmp_path):
    db = tmp_path / "tracker.db"
    a1 = add_manual_application("Backend Intern", "Razorpay", location="Bengaluru", status="Applied", notes="Referred by Ali", db_path=db)
    a2 = add_manual_application("Python Engineer", "Zoho", location="Chennai", status="Saved", db_path=db)

    assert len(list_applications(db_path=db)) == 2
    assert len(list_applications(status="Applied", db_path=db)) == 1
    assert [a.company for a in list_applications(search="ali", db_path=db)] == ["Razorpay"]

    updated = update_application(a2.job_id, status="Interview", next_step="DSA round Monday", notes="Recruiter called", db_path=db)
    assert updated is not None
    assert updated.status == "Interview"
    assert updated.next_step == "DSA round Monday"

    status_map = get_tracked_status_map(db_path=db)
    assert status_map[a1.job_id] == "Applied"
    assert status_map[a2.job_id] == "Interview"

    stats = application_stats(db_path=db)
    assert stats["total"] == 2
    assert stats["Applied"] == 1
    assert stats["Interview"] == 1

    assert delete_application(a1.job_id, db_path=db) is True
    assert delete_application(a1.job_id, db_path=db) is False
    assert get_application(a1.job_id, db_path=db) is None


def test_validation_rejects_bad_status_and_empty_manual_fields(tmp_path):
    db = tmp_path / "tracker.db"
    with pytest.raises(ValueError, match="Invalid status"):
        save_application(_sample_job(), status="HiredForever", db_path=db)

    with pytest.raises(ValueError, match="required"):
        add_manual_application("", "Company", db_path=db)
