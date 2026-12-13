"""CLI runner for Buscar Daily Job Alerts (Windows Task Scheduler & GitHub Actions).

Examples:
    python alerts.py --dry-run      # preview new jobs without sending email or marking seen
    python alerts.py --test-email   # send a test email to verify Gmail SMTP setup
    python alerts.py                # run all enabled alerts & email new jobs
    python alerts.py --query "React developer fresher" --remote --date 3days
"""
from __future__ import annotations

import argparse
import sys

from jobpilot.alerts import (
    VALID_ALERT_DATES,
    AlertError,
    create_saved_search,
    list_saved_searches,
    run_alerts,
    send_test_email,
)


def _ensure_cli_search(args: argparse.Namespace) -> None:
    """Ensure a CLI-specified `--query` exists in saved_searches (handy for GitHub Actions)."""
    kw = (args.query or "").strip()
    if not kw:
        return
    loc = (args.location or "").strip()
    existing = list_saved_searches()
    for s in existing:
        if (
            s.keywords.lower() == kw.lower()
            and s.location.lower() == loc.lower()
            and s.remote_only == bool(args.remote)
        ):
            return
    name = f"{kw} ({loc})" if loc else kw
    if args.remote and "remote" not in name.lower():
        name = f"Remote {name}"
    create_saved_search(
        name=name,
        keywords=kw,
        location=loc,
        remote_only=bool(args.remote),
        date_posted=args.date,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Buscar daily email job alerts")
    ap.add_argument("--dry-run", action="store_true", help="Preview new jobs without sending email or marking seen")
    ap.add_argument("--test-email", action="store_true", help="Send a test email to confirm SMTP settings")
    ap.add_argument("--use-cache", action="store_true", help="Reuse cached search results (useful for local testing)")
    ap.add_argument("--query", default="", help="Ensure this keyword alert exists before running (useful for CI cron)")
    ap.add_argument("--location", default="", help="Optional city/location used with --query")
    ap.add_argument("--remote", action="store_true", help="Remote-only flag used with --query")
    ap.add_argument("--date", default="3days", choices=list(VALID_ALERT_DATES), help="Date window used with --query")
    args = ap.parse_args(argv)

    try:
        if args.test_email:
            recipient = send_test_email()
            print(f"OK: Test email sent to {recipient}")
            return 0

        _ensure_cli_search(args)
        res = run_alerts(dry_run=args.dry_run, use_cache=args.use_cache)
    except AlertError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if not res.findings:
        print("No enabled saved searches found. Create one on the Daily Alerts page or pass --query.")
        return 0

    mode = "DRY RUN" if res.dry_run else "LIVE"
    print(f"[{mode}] Checked {len(res.findings)} alert(s) — {res.total_new_jobs} new job(s) found.")
    for err in res.errors:
        print(f"  ! {err}")

    if res.total_new_jobs > 0:
        print(f"Subject: {res.email_subject}")
        if res.dry_run:
            print("\n" + res.email_text)
        elif res.email_sent:
            print("Email delivered successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
