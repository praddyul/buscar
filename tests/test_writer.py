"""Tests for Phase 4: AI cover letters, recruiter DMs, and tailored resume tips."""
from types import SimpleNamespace

from jobpilot.models import Job
from jobpilot.resume import ResumeProfile, save_resume
from jobpilot.writer import (
    BANNED_CLICHES,
    BulletRewrite,
    CoverLetterDraft,
    TailoredResumeTips,
    generate_cover_letter,
    generate_resume_tips,
)

SAMPLE_RESUME_TEXT = (
    "Aarav Patel - B.Tech CSE 2026, Hyderabad\n"
    "Skills: React, TypeScript, Next.js, Tailwind CSS, Python, FastAPI, SQL, Git\n"
    "Project: Built JobPilot, a multi-source job search bot with Streamlit and Gemini."
)

SAMPLE_PROFILE = ResumeProfile(
    name="Aarav Patel",
    headline="Fresher React & Python Developer",
    years_experience=0.0,
    skills=["React", "TypeScript", "Next.js", "Tailwind CSS", "Python", "FastAPI"],
    target_roles=["Frontend Developer", "React Developer"],
    locations=["Hyderabad"],
    summary="CS graduate with hands-on React, Next.js, and Python projects.",
)

SAMPLE_JOB = Job(
    id="jsearch:react123",
    title="React & Next.js Developer (Fresher)",
    company="Spectre Brain AI",
    location="Remote, India",
    apply_url="https://example.com/apply",
    source="jsearch",
    is_remote=True,
    description="Build web dashboards using React, Next.js App Router, TypeScript, and Tailwind CSS.",
)


def test_cover_letter_prompt_constraints_and_tone_caching(tmp_path):
    db = tmp_path / "t.db"
    resume = save_resume(SAMPLE_RESUME_TEXT, SAMPLE_PROFILE, db_path=db)

    draft_obj = CoverLetterDraft(
        subject_line="Application: React & Next.js Developer — Aarav Patel",
        cover_letter="Hi Spectre Brain AI team,\n\nI built React and Next.js interfaces...",
        recruiter_dm="Hi! I saw your React & Next.js fresher role and built full-stack apps with TypeScript.",
    )
    calls = []

    def fake_llm(prompt, gen_config, **kw):
        calls.append(prompt)
        assert gen_config.response_schema is CoverLetterDraft
        assert BANNED_CLICHES[0] in prompt  # anti-cliché guardrail is sent
        return SimpleNamespace(text=draft_obj.model_dump_json()), "gemini-3.5-flash"

    # 1. First call generates & caches
    d1, src1 = generate_cover_letter(SAMPLE_JOB, resume, tone="concise", db_path=db, llm_fn=fake_llm)
    assert len(calls) == 1
    assert src1 == "gemini-3.5-flash"
    assert d1.subject_line.startswith("Application:")

    # 2. Same tone hits SQLite cache (0 LLM calls)
    d2, src2 = generate_cover_letter(SAMPLE_JOB, resume, tone="concise", db_path=db, llm_fn=fake_llm)
    assert len(calls) == 1
    assert src2 == "cache"
    assert d2.recruiter_dm == d1.recruiter_dm

    # 3. Switching tone triggers a fresh call & caches separately
    _, src3 = generate_cover_letter(SAMPLE_JOB, resume, tone="warm", db_path=db, llm_fn=fake_llm)
    assert len(calls) == 2
    assert src3 == "gemini-3.5-flash"

    # 4. Regenerating with use_cache=False bypasses cache
    _, src4 = generate_cover_letter(SAMPLE_JOB, resume, tone="concise", use_cache=False, db_path=db, llm_fn=fake_llm)
    assert len(calls) == 3
    assert src4 == "gemini-3.5-flash"


def test_resume_tips_generation_and_invalidation_on_resume_change(tmp_path):
    db = tmp_path / "t.db"
    resume1 = save_resume(SAMPLE_RESUME_TEXT, SAMPLE_PROFILE, db_path=db)

    tips_obj = TailoredResumeTips(
        headline_tweak="Frontend Developer | React, Next.js, TypeScript & Tailwind CSS",
        keywords_to_highlight=["React", "Next.js", "TypeScript", "Tailwind CSS"],
        bullet_rewrites=[
            BulletRewrite(
                focus_area="JobPilot Project",
                suggested_bullet="Built a multi-source job search web app with structured AI matching and caching.",
                why="Highlights end-to-end engineering ownership.",
            )
        ],
        gaps_to_address=["No production App Router deployment listed — deploy one Next.js demo on Vercel."],
        interview_focus=["React hooks & state management", "Next.js Server vs Client Components"],
    )
    calls = 0

    def fake_llm(prompt, gen_config, **kw):
        nonlocal calls
        calls += 1
        assert gen_config.response_schema is TailoredResumeTips
        return SimpleNamespace(text=tips_obj.model_dump_json()), "gemini-3.5-flash"

    t1, src1 = generate_resume_tips(SAMPLE_JOB, resume1, db_path=db, llm_fn=fake_llm)
    assert calls == 1 and src1 == "gemini-3.5-flash"
    assert len(t1.bullet_rewrites) == 1

    # Cache hit
    t2, src2 = generate_resume_tips(SAMPLE_JOB, resume1, db_path=db, llm_fn=fake_llm)
    assert calls == 1 and src2 == "cache"
    assert t2.headline_tweak == t1.headline_tweak

    # Updating the resume invalidates the cached tips automatically
    resume2 = save_resume(SAMPLE_RESUME_TEXT + "\nDeployed Next.js dashboard on Vercel.", SAMPLE_PROFILE, db_path=db)
    _, src3 = generate_resume_tips(SAMPLE_JOB, resume2, db_path=db, llm_fn=fake_llm)
    assert calls == 2 and src3 == "gemini-3.5-flash"
