"""Tests for PDF extraction, resume profile parsing, persistence, and batched match scoring."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jobpilot.models import Job
from jobpilot.resume import (
    ResumeError,
    ResumeProfile,
    delete_resume,
    extract_text_from_pdf,
    format_resume_for_agent,
    load_resume,
    parse_resume_profile,
    save_resume,
    score_jobs_against_resume,
)

SAMPLE_RESUME_TEXT = (
    "Shaik Ayaan - B.Tech Computer Science (2026), Hyderabad\n"
    "Skills: Python, React, TypeScript, Next.js, Tailwind CSS, SQL, Git\n"
    "Projects: Built JobPilot, an AI-powered job aggregator using Streamlit and Gemini.\n"
    "Internship: Frontend Intern building responsive React dashboards (3 months)."
)

SAMPLE_PROFILE = ResumeProfile(
    name="Shaik Ayaan",
    headline="Fresher React & Python Developer",
    years_experience=0.0,
    skills=["Python", "React", "TypeScript", "Next.js", "Tailwind CSS", "SQL", "Git"],
    target_roles=["Frontend Developer", "React Developer", "Junior Python Developer"],
    locations=["Hyderabad"],
    summary="CS graduate with hands-on React/Next.js frontend internship and Python AI project experience.",
)


def _make_job(jid: str, title: str, company: str, desc: str) -> Job:
    return Job(
        id=jid,
        title=title,
        company=company,
        location="Hyderabad, Telangana",
        apply_url="https://example.com/apply",
        source="jsearch",
        description=desc,
    )


def test_extract_text_from_pdf_handles_empty_or_invalid_bytes():
    with pytest.raises(ResumeError):
        extract_text_from_pdf(b"")
    with pytest.raises(ResumeError):
        extract_text_from_pdf(b"not a real pdf")


def test_extract_text_from_pdf_cleans_pages():
    fake_pages = [
        SimpleNamespace(extract_text=lambda: "Page 1:  React   Python   Developer  in  Hyderabad"),
        SimpleNamespace(extract_text=lambda: "Projects: Built full-stack apps with FastAPI and SQL."),
    ]
    fake_reader = SimpleNamespace(is_encrypted=False, pages=fake_pages)
    with patch("jobpilot.resume.PdfReader", return_value=fake_reader):
        text = extract_text_from_pdf(b"%PDF-1.4 fake")
    assert "React Python Developer in Hyderabad" in text
    assert "FastAPI and SQL" in text


def test_extract_text_from_pdf_rejects_scanned_empty_pdf():
    fake_reader = SimpleNamespace(is_encrypted=False, pages=[SimpleNamespace(extract_text=lambda: "  ")])
    with patch("jobpilot.resume.PdfReader", return_value=fake_reader):
        with pytest.raises(ResumeError, match="scanned"):
            extract_text_from_pdf(b"%PDF-1.4 scanned")


def test_parse_resume_profile_structured_json():
    def fake_llm(prompt, gen_config, **kw):
        assert gen_config.response_mime_type == "application/json"
        assert gen_config.response_schema is ResumeProfile
        return SimpleNamespace(text=SAMPLE_PROFILE.model_dump_json()), "gemini-3.5-flash"

    profile, model = parse_resume_profile(SAMPLE_RESUME_TEXT, llm_fn=fake_llm)
    assert model == "gemini-3.5-flash"
    assert profile.name == "Shaik Ayaan"
    assert "React" in profile.skills


def test_save_load_delete_resume_roundtrip(tmp_path):
    db = tmp_path / "t.db"
    assert load_resume(db) is None

    saved = save_resume(SAMPLE_RESUME_TEXT, SAMPLE_PROFILE, filename="ayaan.pdf", db_path=db)
    loaded = load_resume(db)
    assert loaded is not None
    assert loaded.filename == "ayaan.pdf"
    assert loaded.content_hash == saved.content_hash
    assert loaded.profile.headline == SAMPLE_PROFILE.headline
    assert "React" in format_resume_for_agent(loaded)

    delete_resume(db)
    assert load_resume(db) is None


def test_score_jobs_batches_maps_indices_and_caches(tmp_path):
    db = tmp_path / "t.db"
    resume = save_resume(SAMPLE_RESUME_TEXT, SAMPLE_PROFILE, db_path=db)
    jobs = [
        _make_job("jsearch:LONG_BASE64_ID_1==", "React Developer (Fresher)", "Acme", "React, TypeScript, Tailwind"),
        _make_job("jsearch:LONG_BASE64_ID_2==", "Senior Java Architect (10+ yrs)", "LegacyCorp", "Java, Spring, 10 yrs"),
    ]

    llm_calls = 0

    def fake_llm(prompt, gen_config, **kw):
        nonlocal llm_calls
        llm_calls += 1
        payload = {
            "matches": [
                {
                    "job_index": 1,
                    "score": 91,
                    "verdict": "Strong Match",
                    "reason": "Direct match on React, TypeScript, and fresher level.",
                    "matching_skills": ["React", "TypeScript", "Tailwind CSS"],
                    "missing_skills": [],
                },
                {
                    "job_index": 2,
                    "score": 18,
                    "verdict": "Low Match",
                    "reason": "Requires 10+ years of Java architecture experience.",
                    "matching_skills": [],
                    "missing_skills": ["Java", "10+ yrs experience"],
                },
            ]
        }
        return SimpleNamespace(text=json.dumps(payload)), "gemini-3.5-flash"

    # First call: 1 batched Gemini call for both jobs
    scores1, src1 = score_jobs_against_resume(jobs, resume, db_path=db, llm_fn=fake_llm)
    assert llm_calls == 1
    assert src1 == "gemini-3.5-flash"
    assert scores1["jsearch:LONG_BASE64_ID_1=="].score == 91
    assert scores1["jsearch:LONG_BASE64_ID_1=="].verdict == "Strong Match"
    assert scores1["jsearch:LONG_BASE64_ID_2=="].score == 18

    # Second call with same resume: 100% cache hit, 0 LLM calls
    scores2, src2 = score_jobs_against_resume(jobs, resume, db_path=db, llm_fn=fake_llm)
    assert llm_calls == 1
    assert src2 == "cache"
    assert scores2["jsearch:LONG_BASE64_ID_1=="].score == 91

    # Upload an updated resume -> new hash automatically invalidates old cached scores
    updated_resume = save_resume(SAMPLE_RESUME_TEXT + "\nAlso learned Docker and Kubernetes.", SAMPLE_PROFILE, db_path=db)
    assert updated_resume.content_hash != resume.content_hash
    scores3, src3 = score_jobs_against_resume(jobs, updated_resume, db_path=db, llm_fn=fake_llm)
    assert llm_calls == 2
    assert src3 == "gemini-3.5-flash"
    assert scores3["jsearch:LONG_BASE64_ID_1=="].score == 91
