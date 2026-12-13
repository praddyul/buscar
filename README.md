# 🧭 Buscar

All-in-one AI job search assistant for India: search multiple job boards in one chat, score every listing against your resume, generate non-cliché cover letters & tailored resume tips, track applications, and get daily email job alerts.

## Features
- **Conversational Multi-Source Search (`pages/0_Chat.py`)** — Ask in plain English (*"remote React jobs, fresher, posted this week"*). Gemini translates your query into structured filters, fans out in parallel to **JSearch** (LinkedIn, Naukri, Shine, Indeed via Google for Jobs) and **Adzuna India**, merges duplicates, and caches results for 6 hours.
- **Resume Match Scoring (`pages/1_Resume.py`)** — Upload a PDF (or paste text). Extracts a structured skill profile once and scores search results 0–100 in a single batched Gemini call with matching skills, honest gaps, and hash-keyed SQLite caching.
- **Cover Letters & Tailored Resume Tips (`jobpilot/writer.py`)** — One-click cover letter (Concise / Warm / Formal), email subject line, LinkedIn recruiter DM, ATS keywords, bullet rewrites, and likely screening topics — grounded strictly in your resume.
- **Application Tracker (`pages/2_Tracker.py`)** — SQLite-backed tracker (`Saved → Applied → Interview → Offer / Rejected / Ghosted`) with inline `st.data_editor`, visual Pipeline Board, manual job entry, and CSV export.
- **Daily Email Alerts (`pages/3_Alerts.py`, `alerts.py`)** — Idempotent daily digest emails (cross-source deduplicated, HTML + plain text, dry-run preview) runnable via Windows Task Scheduler or GitHub Actions.
- **Resilient Gemini Client (`jobpilot/llm.py`)** — Fail-fast model failover (`gemini-3.8-flash` → `3.7-flash` → `3.5-flash` → `3.5-flash-lite`) with a 5-minute circuit breaker when a model returns `503`/`429`.

## Local Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # fill in your API keys
python -m jobpilot.config   # verify configured keys
streamlit run app.py        # open http://localhost:8501
```

## Running Tests & Health Checks

```powershell
pytest -v                        # full offline unit + UI test suite
python scripts\check_apis.py     # live check of Gemini, JSearch & Adzuna
python alerts.py --dry-run       # preview daily email alerts without sending
python alerts.py --test-email    # verify Gmail App Password SMTP setup
```

## Automating Daily Alerts

### Option A: Windows Task Scheduler (local laptop)
Open **🔔 Daily Alerts** in the app and copy the one-line `schtasks /Create ...` command, or run:
```powershell
schtasks /Create /TN "BuscarDailyJobAlerts" /SC DAILY /ST 09:00 /TR "\"C:\path\to\.venv\Scripts\python.exe\" \"C:\path\to\alerts.py\"" /F
```

### Option B: GitHub Actions (cloud cron, runs even when your PC is off)
1. Push this repo to GitHub (never commit `.env` — it is in `.gitignore`).
2. Add Repository **Secrets** under *Settings → Secrets and variables → Actions*:
   - `GEMINI_API_KEY`, `RAPIDAPI_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`
   - `SMTP_USER`, `SMTP_PASSWORD` (Gmail App Password), `ALERT_TO_EMAIL`
3. Optionally add Repository **Variables**: `ALERT_QUERY` (e.g. `React developer fresher`), `ALERT_LOCATION` (e.g. `Hyderabad`).
4. `.github/workflows/daily_alerts.yml` runs automatically every day at **8:30 AM IST** (and supports manual dry-run tests from the Actions tab).

## Deploying Free on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets**, paste your keys in TOML format:
   ```toml
   GEMINI_API_KEY = "..."
   GEMINI_MODEL = "gemini-3.8-flash"
   RAPIDAPI_KEY = "..."
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   SMTP_HOST = "smtp.gmail.com"
   SMTP_PORT = "587"
   SMTP_USER = "you@gmail.com"
   SMTP_PASSWORD = "xxxx xxxx xxxx xxxx"
   ALERT_TO_EMAIL = "you@gmail.com"
   ```
4. Click **Deploy** — `jobpilot/config.py` reads `st.secrets` automatically!

> **Note on cloud storage:** Streamlit Community Cloud uses ephemeral disk storage (SQLite resets when the container sleeps/reboots). Use the **⬇️ Export CSV** button in the Tracker for backups, or run Buscar locally when you want permanent SQLite persistence.
