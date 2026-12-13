"""End-to-end Streamlit UI smoke tests across all 4 pages of Buscar (no real API calls)."""
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from jobpilot import alerts, config, db, resume


def test_all_four_pages_render_cleanly_with_populated_data(tmp_path):
    tmp_db = tmp_path / "ui_e2e.db"

    # Seed resume, tracker rows, and a saved alert so every UI branch executes
    prof = resume.ResumeProfile(
        name="Test Candidate",
        headline="Fresher React & Python Developer",
        years_experience=0.0,
        skills=["React", "TypeScript", "Python"],
        target_roles=["Frontend Developer"],
        locations=["Hyderabad"],
        summary="CS graduate with full-stack projects.",
    )
    resume.save_resume("React TypeScript Python projects " * 5, prof, filename="resume.pdf", db_path=tmp_db)
    db.add_manual_application("Frontend Engineer", "Swiggy", location="Bengaluru", status="Applied", db_path=tmp_db)
    db.add_manual_application("Python Developer", "Zoho", location="Chennai", status="Interview", db_path=tmp_db)
    alerts.create_saved_search("Remote React", "React fresher", remote_only=True, db_path=tmp_db)

    with patch.object(config, "DB_PATH", tmp_db):
        at = AppTest.from_file(str(config.ROOT / "app.py")).run(timeout=15)
        assert not at.exception
        assert "Find jobs in one place" in [h.value for h in at.header]

        at.switch_page("pages/1_Resume.py").run(timeout=15)
        assert not at.exception
        assert any("Resume" in h.value for h in at.header)

        at.switch_page("pages/2_Tracker.py").run(timeout=15)
        assert not at.exception
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Total Tracked"] == "2"
        assert metrics["🎯 Interviews"] == "1"

        at.switch_page("pages/3_Alerts.py").run(timeout=15)
        assert not at.exception
        assert any("Daily Email Job Alerts" in h.value for h in at.header)
