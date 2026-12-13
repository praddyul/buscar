"""Resume PDF parsing, structured profile extraction, and batched job match scoring.

Key engineering patterns demonstrated here:
1. Structured Outputs (Pydantic + response_schema): guarantees valid JSON matching our types.
2. Batching: scores up to 15 jobs in ONE Gemini call instead of 15 separate API calls.
3. Short-index mapping: passes integer indices (1..N) to the LLM instead of long base64 job IDs,
   eliminating ID copy-paste typos and saving tokens.
4. Hash-keyed SQLite cache: caches scores by (resume_hash, job_id), so uploading an updated
   resume automatically invalidates old scores.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, Literal

from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

from jobpilot import config
from jobpilot.llm import LLMError, generate_with_fallback
from jobpilot.models import Job

Verdict = Literal["Strong Match", "Good Match", "Stretch", "Low Match"]

MAX_RESUME_CHARS = 12_000  # enough for a 3-4 page resume without wasting tokens


class ResumeError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


# ---------- Structured LLM schemas ----------


class ResumeProfile(BaseModel):
    name: str = Field(default="Candidate", description="Candidate's full name if present, else 'Candidate'.")
    headline: str = Field(description="Short 5-10 word professional headline, e.g. 'Fresher React & Python Developer'.")
    years_experience: float = Field(default=0.0, ge=0.0, description="Total years of relevant experience (0 for fresher/student).")
    skills: list[str] = Field(default_factory=list, description="Key technical skills, languages, frameworks, and tools (max 25).")
    target_roles: list[str] = Field(default_factory=list, description="3 to 5 job titles that best match this resume.")
    locations: list[str] = Field(default_factory=list, description="Preferred or current cities/locations mentioned in resume.")
    summary: str = Field(description="Concise 2-3 sentence summary of background, key projects, and strengths.")


class _IndexedJobMatch(BaseModel):
    job_index: int = Field(description="The 1-based integer index of the job from the input list.")
    score: int = Field(ge=0, le=100, description="Match score from 0 (poor fit) to 100 (ideal fit).")
    verdict: Verdict = Field(description="One of: 'Strong Match', 'Good Match', 'Stretch', 'Low Match'.")
    reason: str = Field(description="One crisp sentence (max 25 words) explaining the score honestly.")
    matching_skills: list[str] = Field(default_factory=list, description="Up to 5 relevant skills the candidate already has.")
    missing_skills: list[str] = Field(default_factory=list, description="Up to 4 key requirements/skills or experience gaps.")


class _BatchMatchResponse(BaseModel):
    matches: list[_IndexedJobMatch]


class JobMatch(BaseModel):
    """Public match result keyed to a real Job.id."""

    job_id: str
    score: int = Field(ge=0, le=100)
    verdict: Verdict
    reason: str
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)


@dataclass
class SavedResume:
    filename: str
    raw_text: str
    content_hash: str
    profile: ResumeProfile
    updated_at: float


# ---------- PDF extraction ----------


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract clean plain text from an uploaded PDF file."""
    if not pdf_bytes:
        raise ResumeError("The uploaded file is empty.")
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise ResumeError("This PDF is password-protected. Please upload an unlocked PDF or paste the text.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except ResumeError:
        raise
    except Exception as e:
        raise ResumeError(f"Could not read PDF file: {e}") from e

    text = "\n\n".join(p for p in pages if p)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if len(text) < 40:
        raise ResumeError(
            "Almost no text could be extracted from this PDF. "
            "If it's a scanned image PDF, copy and paste your resume text in the 'Paste Text' tab instead."
        )
    return text


def compute_resume_hash(raw_text: str) -> str:
    normalized = " ".join(raw_text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


# ---------- SQLite persistence & score cache ----------


@contextmanager
def _db_conn(db_path=None) -> Iterator[sqlite3.Connection]:
    """Open SQLite, commit on success, and ALWAYS close the handle (important on Windows)."""
    conn = sqlite3.connect(db_path or config.DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS resume_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                filename TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS match_cache (
                resume_hash TEXT NOT NULL,
                job_id TEXT NOT NULL,
                match_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (resume_hash, job_id)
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


def save_resume(
    raw_text: str,
    profile: ResumeProfile,
    *,
    filename: str = "resume.txt",
    db_path=None,
) -> SavedResume:
    cleaned = raw_text.strip()
    content_hash = compute_resume_hash(cleaned)
    now = time.time()
    with _db_conn(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO resume_profile
                (id, filename, raw_text, content_hash, profile_json, updated_at)
            VALUES (1, ?, ?, ?, ?, ?)
            """,
            (filename, cleaned, content_hash, profile.model_dump_json(), now),
        )
    return SavedResume(
        filename=filename,
        raw_text=cleaned,
        content_hash=content_hash,
        profile=profile,
        updated_at=now,
    )


def load_resume(db_path=None) -> SavedResume | None:
    with _db_conn(db_path) as conn:
        row = conn.execute(
            "SELECT filename, raw_text, content_hash, profile_json, updated_at FROM resume_profile WHERE id = 1"
        ).fetchone()
    if not row:
        return None
    return SavedResume(
        filename=row[0],
        raw_text=row[1],
        content_hash=row[2],
        profile=ResumeProfile.model_validate_json(row[3]),
        updated_at=row[4],
    )


def delete_resume(db_path=None) -> None:
    with _db_conn(db_path) as conn:
        conn.execute("DELETE FROM resume_profile WHERE id = 1")
        conn.execute("DELETE FROM match_cache")


def _load_cached_matches(resume_hash: str, job_ids: list[str], db_path=None) -> dict[str, JobMatch]:
    if not job_ids:
        return {}
    placeholders = ",".join("?" for _ in job_ids)
    with _db_conn(db_path) as conn:
        rows = conn.execute(
            f"SELECT job_id, match_json FROM match_cache WHERE resume_hash = ? AND job_id IN ({placeholders})",
            [resume_hash, *job_ids],
        ).fetchall()
    return {jid: JobMatch.model_validate_json(payload) for jid, payload in rows}


def _save_cached_matches(resume_hash: str, matches: dict[str, JobMatch], db_path=None) -> None:
    if not matches:
        return
    now = time.time()
    rows = [(resume_hash, jid, m.model_dump_json(), now) for jid, m in matches.items()]
    with _db_conn(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO match_cache (resume_hash, job_id, match_json, created_at) VALUES (?, ?, ?, ?)",
            rows,
        )


# ---------- Gemini structured extraction & batched scoring ----------


def parse_resume_profile(
    raw_text: str,
    *,
    llm_fn: Callable[..., tuple] = generate_with_fallback,
) -> tuple[ResumeProfile, str]:
    """Use Gemini structured JSON output to extract a ResumeProfile."""
    text = (raw_text or "").strip()
    if len(text) < 40:
        raise ResumeError("Resume text is too short to analyze (need at least 40 characters).")

    prompt = (
        "Extract a structured candidate profile from the resume below.\n"
        "Be accurate — do not invent skills or experience not supported by the text.\n"
        "For freshers/students with only internships or projects, set years_experience to 0 "
        "(or 0.5 if they have substantial internships).\n\n"
        f"RESUME:\n{text[:MAX_RESUME_CHARS]}"
    )
    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ResumeProfile,
        temperature=0.1,
    )
    resp, model_used = llm_fn(prompt, gen_config)
    raw_json = (getattr(resp, "text", None) or "").strip()
    if not raw_json:
        raise LLMError("Gemini returned an empty response while parsing your resume.")
    try:
        profile = ResumeProfile.model_validate_json(raw_json)
    except Exception as e:
        raise LLMError(f"Could not parse structured resume profile: {e}") from e
    return profile, model_used


def _verdict_for_score(score: int) -> Verdict:
    if score >= 80:
        return "Strong Match"
    if score >= 60:
        return "Good Match"
    if score >= 40:
        return "Stretch"
    return "Low Match"


def score_jobs_against_resume(
    jobs: list[Job],
    resume: SavedResume,
    *,
    use_cache: bool = True,
    db_path=None,
    llm_fn: Callable[..., tuple] = generate_with_fallback,
    batch_size: int = 15,
) -> tuple[dict[str, JobMatch], str]:
    """Score all jobs against the saved resume using batched Gemini calls + SQLite cache.

    Returns ({job_id: JobMatch}, model_used_or_cache).
    """
    if not jobs:
        return {}, ""

    results: dict[str, JobMatch] = {}
    if use_cache:
        results.update(_load_cached_matches(resume.content_hash, [j.id for j in jobs], db_path))

    pending = [j for j in jobs if j.id not in results]
    if not pending:
        return results, "cache"

    profile_summary = {
        "headline": resume.profile.headline,
        "years_experience": resume.profile.years_experience,
        "skills": resume.profile.skills,
        "target_roles": resume.profile.target_roles,
        "locations": resume.profile.locations,
        "summary": resume.profile.summary,
    }

    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=_BatchMatchResponse,
        temperature=0.1,
    )

    model_used = ""
    newly_scored: dict[str, JobMatch] = {}

    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        jobs_payload = [
            {
                "job_index": idx,
                "title": j.title,
                "company": j.company,
                "location": j.location,
                "is_remote": j.is_remote,
                "description": (j.description or "")[:900],
            }
            for idx, j in enumerate(batch, 1)
        ]

        prompt = (
            "You are a candid technical recruiter scoring how well each job fits the candidate.\n"
            "Scoring rubric:\n"
            "- 80-100 (Strong Match): core skills & experience level align closely.\n"
            "- 60-79 (Good Match): most core skills match; minor gaps or slight stretch.\n"
            "- 40-59 (Stretch): partial overlap OR asks for notably more experience (e.g. 3+ yrs for a fresher).\n"
            "- 0-39 (Low Match): wrong tech stack, domain, or senior/lead role far beyond candidate level.\n"
            "Return one match entry for EVERY job_index in the input list.\n\n"
            f"CANDIDATE PROFILE:\n{json.dumps(profile_summary, ensure_ascii=False)}\n\n"
            f"JOBS TO SCORE:\n{json.dumps(jobs_payload, ensure_ascii=False)}"
        )

        resp, model_used = llm_fn(prompt, gen_config, preferred_model=model_used or None)
        raw_json = (getattr(resp, "text", None) or "").strip()
        if not raw_json:
            raise LLMError("Gemini returned an empty response while scoring jobs.")

        parsed = _BatchMatchResponse.model_validate_json(raw_json)
        for item in parsed.matches:
            if 1 <= item.job_index <= len(batch):
                job = batch[item.job_index - 1]
                score = max(0, min(100, int(item.score)))
                newly_scored[job.id] = JobMatch(
                    job_id=job.id,
                    score=score,
                    verdict=_verdict_for_score(score),
                    reason=item.reason.strip(),
                    matching_skills=item.matching_skills[:5],
                    missing_skills=item.missing_skills[:4],
                )

    if use_cache and newly_scored:
        _save_cached_matches(resume.content_hash, newly_scored, db_path)

    results.update(newly_scored)
    return results, model_used


def format_resume_for_agent(resume: SavedResume | None) -> str:
    """Compact resume summary to give JobAgent context for 'find jobs for my resume' prompts."""
    if not resume:
        return ""
    p = resume.profile
    skills = ", ".join(p.skills[:15]) or "unspecified"
    roles = ", ".join(p.target_roles[:4]) or "unspecified"
    locs = ", ".join(p.locations[:3]) or "India"
    return (
        f"Headline: {p.headline}\n"
        f"Experience: {p.years_experience:g} years\n"
        f"Top skills: {skills}\n"
        f"Target roles: {roles}\n"
        f"Locations mentioned: {locs}\n"
        f"Summary: {p.summary}"
    )
