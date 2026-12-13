"""Central place for settings. Reads from `.env`, OS env vars, OR Streamlit Cloud `st.secrets`.

Why: keeping secrets out of code lets the exact same codebase run locally (via `.env`),
in CI / GitHub Actions (via env vars), and on Streamlit Community Cloud (via `st.secrets`).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "jobpilot.db"


def _get_secret(name: str, default: str = "") -> str:
    """Read a setting from OS env / `.env` first, falling back to `st.secrets` if running in Streamlit."""
    val = os.getenv(name)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def reload() -> None:
    """Re-read `.env` and `st.secrets` so updated keys take effect without restarting Streamlit."""
    global GEMINI_API_KEY, GEMINI_MODEL, RAPIDAPI_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
    global SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, ALERT_TO_EMAIL
    load_dotenv(ROOT / ".env", override=True)
    GEMINI_API_KEY = _get_secret("GEMINI_API_KEY", "")
    GEMINI_MODEL = _get_secret("GEMINI_MODEL", "gemini-3.8-flash")
    RAPIDAPI_KEY = _get_secret("RAPIDAPI_KEY", "")
    ADZUNA_APP_ID = _get_secret("ADZUNA_APP_ID", "")
    ADZUNA_APP_KEY = _get_secret("ADZUNA_APP_KEY", "")
    SMTP_HOST = _get_secret("SMTP_HOST", "smtp.gmail.com")
    SMTP_PORT = int(_get_secret("SMTP_PORT", "587") or "587")
    SMTP_USER = _get_secret("SMTP_USER", "")
    SMTP_PASSWORD = _get_secret("SMTP_PASSWORD", "")
    ALERT_TO_EMAIL = _get_secret("ALERT_TO_EMAIL", "") or SMTP_USER


GEMINI_API_KEY = ""
GEMINI_MODEL = "gemini-3.8-flash"
RAPIDAPI_KEY = ""
ADZUNA_APP_ID = ""
ADZUNA_APP_KEY = ""
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USER = ""
SMTP_PASSWORD = ""
ALERT_TO_EMAIL = ""

reload()


def smtp_configured() -> bool:
    return bool(SMTP_HOST and SMTP_USER and SMTP_PASSWORD and ALERT_TO_EMAIL)


def check_keys() -> dict[str, bool]:
    """Return which keys are configured (True/False), without revealing them."""
    return {
        "GEMINI_API_KEY": bool(GEMINI_API_KEY),
        "RAPIDAPI_KEY": bool(RAPIDAPI_KEY),
        "ADZUNA_APP_ID + ADZUNA_APP_KEY": bool(ADZUNA_APP_ID and ADZUNA_APP_KEY),
        "SMTP_EMAIL_ALERTS": smtp_configured(),
    }


if __name__ == "__main__":
    for name, ok in check_keys().items():
        print(f"{'OK     ' if ok else 'MISSING'}  {name}")
