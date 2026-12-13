"""AI cover letter, recruiter DM, and tailored resume tips generator (Phase 4).

Key prompt-engineering principles demonstrated here:
1. Anti-cliché constraints: explicitly bans generic AI filler ("I am thrilled to express my
   enthusiasm...", "fast-paced environment", "leverage my synergy") so output reads human.
2. Strict grounding: forbids inventing degrees, metrics, or skills absent from the resume.
3. Structured outputs (Pydantic): produces cleanly separated fields (subject line, letter,
   recruiter DM; headline tweak, ATS keywords, bullet rewrites, gap framing) for rich UI.
4. Hash-keyed SQLite cache: avoids burning API quota when re-opening drafts for the same
   (resume_hash, job_id, kind, tone).
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Callable, Iterator, Literal

from google.genai import types
from pydantic import BaseModel, Field

from jobpilot import config
from jobpilot.llm import LLMError, generate_with_fallback
from jobpilot.models import Job
from jobpilot.resume import MAX_RESUME_CHARS, SavedResume

Tone = Literal["concise", "warm", "formal"]

TONE_GUIDANCE: dict[Tone, str] = {
    "concise": "Direct, crisp, confident, zero fluff — ideal for Indian startups and product tech companies.",
    "warm": "Friendly, curious, personable, and human — shows genuine interest in the product/team without gushing.",
    "formal": "Polished, structured, and professional — suited for large enterprises, banks, and consulting firms.",
}

BANNED_CLICHES = (
    "I am writing to express my interest",
    "thrilled to apply",
    "passionate team player",
    "fast-paced environment",
    "hit the ground running",
    "leverage my skills",
    "synergy",
    "esteemed organization",
    "dear sir/madam",
)


# ---------- Structured schemas ----------


class CoverLetterDraft(BaseModel):
    subject_line: str = Field(
        description="Short, specific email/application subject line (under 75 chars), e.g. 'Application: Frontend Developer (React/Next.js) — Name'."
    )
    cover_letter: str = Field(
        description=(
            "Complete cover letter (150-220 words, 3 concise paragraphs, plain text with line breaks). "
            "Must sound natural and reference concrete projects/skills from the resume."
        )
    )
    recruiter_dm: str = Field(
        description=(
            "Short 2-3 sentence LinkedIn DM / recruiter intro note (under 65 words) "
            "ready to send to a hiring manager or recruiter."
        )
    )


class BulletRewrite(BaseModel):
    focus_area: str = Field(description="Which resume section or project this bullet strengthens (e.g. 'Buscar Project' or 'Frontend Internship').")
    suggested_bullet: str = Field(description="A crisp, ready-to-paste resume bullet tailored to this job without inventing fake metrics.")
    why: str = Field(description="One short sentence explaining why this wording helps for this specific role.")


class TailoredResumeTips(BaseModel):
    headline_tweak: str = Field(description="Suggested 1-line resume headline/summary tailored to this specific role.")
    keywords_to_highlight: list[str] = Field(
        default_factory=list,
        description="Up to 8 ATS keywords from the job description that genuinely fit the candidate's real background.",
    )
    bullet_rewrites: list[BulletRewrite] = Field(
        default_factory=list,
        description="2 to 4 concrete resume bullet upgrades grounded in the candidate's actual projects/experience.",
    )
    gaps_to_address: list[str] = Field(
        default_factory=list,
        description="1 to 3 honest gaps between the resume and JD, each with a practical way to frame or bridge it.",
    )
    interview_focus: list[str] = Field(
        default_factory=list,
        description="2 to 3 likely screening/interview topics specific to this role and resume.",
    )


# ---------- SQLite cache ----------


@contextmanager
def _db_conn(db_path=None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path or config.DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS writer_cache (
                resume_hash TEXT NOT NULL,
                job_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                tone TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (resume_hash, job_id, kind, tone)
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


def _cache_get(resume_hash: str, job_id: str, kind: str, tone: str, db_path=None) -> str | None:
    with _db_conn(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM writer_cache WHERE resume_hash=? AND job_id=? AND kind=? AND tone=?",
            (resume_hash, job_id, kind, tone),
        ).fetchone()
    return row[0] if row else None


def _cache_put(resume_hash: str, job_id: str, kind: str, tone: str, payload_json: str, db_path=None) -> None:
    with _db_conn(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO writer_cache
                (resume_hash, job_id, kind, tone, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (resume_hash, job_id, kind, tone, payload_json, time.time()),
        )


def _job_context(job: Job) -> dict:
    return {
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "is_remote": job.is_remote,
        "employment_type": job.employment_type,
        "description": (job.description or "No description provided.")[:3000],
    }


# ---------- Generators ----------


def generate_cover_letter(
    job: Job,
    resume: SavedResume,
    *,
    tone: Tone = "concise",
    use_cache: bool = True,
    db_path=None,
    llm_fn: Callable[..., tuple] = generate_with_fallback,
) -> tuple[CoverLetterDraft, str]:
    """Generate a tailored, human-sounding cover letter + recruiter DM for one job."""
    clean_tone: Tone = tone if tone in TONE_GUIDANCE else "concise"

    if use_cache:
        cached = _cache_get(resume.content_hash, job.id, "cover_letter", clean_tone, db_path)
        if cached:
            return CoverLetterDraft.model_validate_json(cached), "cache"

    prompt = (
        "Write a tailored job application cover letter AND a short recruiter DM for the candidate below.\n\n"
        f"TONE: {clean_tone.upper()} — {TONE_GUIDANCE[clean_tone]}\n\n"
        "STRICT WRITING RULES:\n"
        "1. Ground every claim strictly in the candidate's resume. NEVER invent companies, degrees, years of experience, or fake metrics.\n"
        "2. Connect 2-3 specific projects or skills from the resume directly to what this job description asks for.\n"
        "3. Keep the cover letter tight: 150-220 words across 3 clean paragraphs (Hook -> Proof -> Next step). Use the candidate's real name in the sign-off.\n"
        "4. Sound like a capable human engineer, NOT an AI template. NEVER use clichés such as: "
        + ", ".join(f'"{c}"' for c in BANNED_CLICHES)
        + ".\n"
        "5. If the job asks for something the candidate hasn't used yet, don't lie — emphasize fast learning or adjacent skills.\n\n"
        f"TARGET JOB:\n{json.dumps(_job_context(job), ensure_ascii=False)}\n\n"
        f"CANDIDATE RESUME ({resume.profile.name}):\n{resume.raw_text[:MAX_RESUME_CHARS]}"
    )

    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=CoverLetterDraft,
        temperature=0.55,
    )
    resp, model_used = llm_fn(prompt, gen_config)
    raw_json = (getattr(resp, "text", None) or "").strip()
    if not raw_json:
        raise LLMError("Gemini returned an empty response while drafting the cover letter.")

    draft = CoverLetterDraft.model_validate_json(raw_json)
    _cache_put(resume.content_hash, job.id, "cover_letter", clean_tone, draft.model_dump_json(), db_path)
    return draft, model_used


def generate_resume_tips(
    job: Job,
    resume: SavedResume,
    *,
    use_cache: bool = True,
    db_path=None,
    llm_fn: Callable[..., tuple] = generate_with_fallback,
) -> tuple[TailoredResumeTips, str]:
    """Generate concrete, job-specific resume tailoring tips and bullet upgrades."""
    if use_cache:
        cached = _cache_get(resume.content_hash, job.id, "resume_tips", "default", db_path)
        if cached:
            return TailoredResumeTips.model_validate_json(cached), "cache"

    prompt = (
        "You are a senior hiring manager helping a candidate tailor their resume for a specific job.\n\n"
        "STRICT RULES:\n"
        "1. Be brutally practical and specific to THIS job description and THIS candidate's actual resume.\n"
        "2. NEVER tell the candidate to lie or add skills they don't have. Only put skills in "
        "`keywords_to_highlight` if the candidate genuinely has them or closely adjacent experience.\n"
        "3. In `bullet_rewrites`, rewrite or sharpen bullets from their REAL projects/internships/work "
        "to mirror the job's language without fabricating numbers (use placeholders like '[X%]' only if suggesting they measure something).\n"
        "4. In `gaps_to_address`, be honest about missing requirements (e.g. '2+ yrs exp', 'Docker') and suggest a realistic way to handle each.\n\n"
        f"TARGET JOB:\n{json.dumps(_job_context(job), ensure_ascii=False)}\n\n"
        f"CANDIDATE RESUME ({resume.profile.name}):\n{resume.raw_text[:MAX_RESUME_CHARS]}"
    )

    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=TailoredResumeTips,
        temperature=0.35,
    )
    resp, model_used = llm_fn(prompt, gen_config)
    raw_json = (getattr(resp, "text", None) or "").strip()
    if not raw_json:
        raise LLMError("Gemini returned an empty response while generating resume tips.")

    tips = TailoredResumeTips.model_validate_json(raw_json)
    _cache_put(resume.content_hash, job.id, "resume_tips", "default", tips.model_dump_json(), db_path)
    return tips, model_used
