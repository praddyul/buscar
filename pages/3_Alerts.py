"""Daily Email Alerts page (Phase 6): manage saved searches, preview emails, and schedule on Windows."""
from __future__ import annotations

from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

from jobpilot import config
from jobpilot.alerts import (
    VALID_ALERT_DATES,
    AlertError,
    clear_seen_jobs,
    create_saved_search,
    delete_saved_search,
    list_alert_runs,
    list_saved_searches,
    run_alerts,
    send_test_email,
    toggle_saved_search,
)
from jobpilot.resume import load_resume

DATE_LABELS = {
    "today": "Last 24 hours",
    "3days": "Last 3 days",
    "week": "Last 7 days",
    "month": "Last 30 days",
    "any": "Any time",
}


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return "Never"
    return datetime.fromtimestamp(ts).strftime("%d %b %Y, %I:%M %p")


def _render_smtp_banner() -> bool:
    config.reload()
    ready = config.smtp_configured()
    with st.container(border=True):
        left, right = st.columns([4, 1.4])
        with left:
            if ready:
                st.success(
                    f"📧 **Email alerts configured** — sending via `{config.SMTP_HOST}` "
                    f"from `{config.SMTP_USER}` to `{config.ALERT_TO_EMAIL}`"
                )
            else:
                st.warning(
                    "📧 **Email not configured yet.** You can create alerts and run **Dry-Run Previews** right now. "
                    "To deliver real emails, add your Gmail App Password to `.env`."
                )
        with right:
            if ready:
                if st.button("✉️ Send Test Email", width="stretch"):
                    with st.spinner("Sending test email..."):
                        try:
                            to_addr = send_test_email()
                        except AlertError as e:
                            st.error(str(e))
                        else:
                            st.toast(f"Test email sent to {to_addr}!")
                            st.success(f"Sent to {to_addr} — check your inbox (and spam folder).")
            else:
                if st.button("🔄 Reload .env", width="stretch"):
                    config.reload()
                    st.rerun()

        if not ready:
            with st.expander("How to set up Gmail email alerts (2 minutes, free)"):
                st.markdown(
                    """
1. Turn on **2-Step Verification** on your Google account if it isn't already on.
2. Open [Google App Passwords](https://myaccount.google.com/apppasswords), enter app name **Buscar**, and click **Create**.
3. Copy the 16-character App Password (spaces don't matter).
4. Open `.env` in your project folder and fill in:
```ini
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=yourname@gmail.com
SMTP_PASSWORD=xxxx xxxx xxxx xxxx
ALERT_TO_EMAIL=yourname@gmail.com
```
5. Save `.env` (**Ctrl+S**) and click **🔄 Reload .env** above — no server restart needed!
"""
                )
    return ready


def _render_create_form(has_resume: bool) -> None:
    with st.expander("➕ Create a new job alert", expanded=len(list_saved_searches()) == 0):
        with st.form("create_alert_form", clear_on_submit=True):
            c1, c2 = st.columns([1.4, 2])
            name = c1.text_input("Alert Name", placeholder="e.g. Remote React Fresher")
            keywords = c2.text_input("Keywords *", placeholder="e.g. React developer fresher")

            c3, c4, c5 = st.columns([1.6, 1.3, 1.1])
            location = c3.text_input("Location (optional)", placeholder="e.g. Hyderabad, Bengaluru")
            date_posted = c4.selectbox(
                "Posted Within",
                options=list(VALID_ALERT_DATES),
                index=1,  # default: 3days
                format_func=lambda d: DATE_LABELS[d],
            )
            remote_only = c5.checkbox("Remote only", value=False)

            min_score = st.slider(
                "Minimum Resume Match Score (0 = send all new jobs)",
                min_value=0,
                max_value=90,
                value=0,
                step=5,
                disabled=not has_resume,
                help=(
                    "Only email jobs scoring at least this % against your saved resume."
                    if has_resume
                    else "Upload your resume on the Resume & Match page to filter alerts by match score."
                ),
            )

            if st.form_submit_button("Create Alert", type="primary"):
                try:
                    created = create_saved_search(
                        name=name,
                        keywords=keywords,
                        location=location,
                        remote_only=remote_only,
                        date_posted=date_posted,
                        min_match_score=min_score if has_resume else 0,
                    )
                except ValueError as e:
                    st.error(str(e))
                else:
                    st.toast(f"Created alert: {created.name}")
                    st.rerun()


def _render_saved_alerts() -> list:
    searches = list_saved_searches()
    st.subheader(f"Saved Alerts ({len(searches)})")
    if not searches:
        st.info("No saved alerts yet. Create one above, or click **🔔 Save as Daily Alert** after any chat search!")
        return []

    for s in searches:
        with st.container(border=True):
            left, mid, right = st.columns([3.8, 1.5, 1.7])
            with left:
                status_icon = "🟢" if s.enabled else "⏸️"
                st.markdown(f"**{status_icon} {s.name}**")
                bits = [f'Keywords: `{s.keywords}`']
                if s.location:
                    bits.append(f"📍 {s.location}")
                if s.remote_only:
                    bits.append("🏠 Remote")
                bits.append(f"🕒 {DATE_LABELS.get(s.date_posted, s.date_posted)}")
                if s.min_match_score > 0:
                    bits.append(f"🎯 ≥ {s.min_match_score}% match")
                st.caption(" · ".join(bits))
                st.caption(f"Last run: {_fmt_ts(s.last_run_at)} · Last new jobs: {s.last_new_count}")

            with mid:
                new_enabled = st.toggle(
                    "Active",
                    value=s.enabled,
                    key=f"toggle_alert_{s.id}",
                )
                if new_enabled != s.enabled:
                    toggle_saved_search(s.id, new_enabled)
                    st.rerun()

            with right:
                b1, b2 = st.columns(2)
                if b1.button("↺ Reset", key=f"reset_seen_{s.id}", help="Forget seen jobs for this alert so they appear again"):
                    n = clear_seen_jobs(s.id)
                    st.toast(f"Cleared {n} seen job(s) for {s.name}")
                if b2.button("🗑️", key=f"del_alert_{s.id}", help="Delete alert"):
                    delete_saved_search(s.id)
                    st.toast(f"Deleted alert: {s.name}")
                    st.rerun()
    return searches


def _render_windows_scheduler_guide() -> None:
    python_exe = config.ROOT / ".venv" / "Scripts" / "python.exe"
    script_path = config.ROOT / "alerts.py"
    task_cmd = f'\\"{python_exe}\\" \\"{script_path}\\"'
    create_cmd = (
        f'schtasks /Create /TN "BuscarDailyJobAlerts" /SC DAILY /ST 09:00 '
        f'/TR "{task_cmd}" /F'
    )
    with st.expander("⏰ Automate daily at 9:00 AM with Windows Task Scheduler"):
        st.markdown(
            "Run this once in PowerShell to make Windows automatically check your alerts every morning at **9:00 AM**:"
        )
        st.code(create_cmd, language="powershell")
        st.markdown("**Helpful commands to test or remove the scheduled task:**")
        st.code(
            'schtasks /Run /TN "BuscarDailyJobAlerts"      # trigger immediately\n'
            'schtasks /Query /TN "BuscarDailyJobAlerts"    # check next run time\n'
            'schtasks /Delete /TN "BuscarDailyJobAlerts" /F # remove schedule',
            language="powershell",
        )


def main() -> None:
    st.header("🔔 Daily Email Job Alerts")
    st.caption(
        "Save your searches once. Buscar checks for fresh jobs, skips anything you've already seen, "
        "scores them against your resume, and emails you a clean digest."
    )

    smtp_ready = _render_smtp_banner()
    resume = load_resume()

    _render_create_form(has_resume=resume is not None)
    searches = _render_saved_alerts()

    if searches:
        st.divider()
        st.subheader("Run Alerts Now")
        use_cache = st.checkbox(
            "Use cached search results (saves API quota while testing)",
            value=False,
        )
        c1, c2, _ = st.columns([1.6, 1.8, 3])
        preview_clicked = c1.button("👀 Preview Email (Dry Run)", width="stretch")
        send_clicked = c2.button(
            "📨 Run & Send Email Now",
            type="primary",
            disabled=not smtp_ready,
            width="stretch",
        )

        if preview_clicked or send_clicked:
            is_dry = preview_clicked
            label = "Running dry-run preview..." if is_dry else "Searching for new jobs and sending email..."
            with st.spinner(label):
                try:
                    batch = run_alerts(dry_run=is_dry, use_cache=use_cache)
                except AlertError as e:
                    st.error(str(e))
                else:
                    if batch.errors:
                        for err in batch.errors:
                            st.warning(err)

                    if batch.total_new_jobs == 0:
                        st.info("No brand-new matching jobs found right now (all current listings were already seen).")
                    else:
                        if batch.email_sent:
                            st.success(
                                f"✅ Emailed **{batch.total_new_jobs} new job(s)** to `{config.ALERT_TO_EMAIL}`! "
                                f"Subject: `{batch.email_subject}`"
                            )
                        else:
                            st.success(
                                f"👀 Dry run found **{batch.total_new_jobs} new job(s)** "
                                f"(nothing sent or marked seen). Subject: `{batch.email_subject}`"
                            )
                        with st.expander("Email preview", expanded=True):
                            components.html(batch.email_html, height=520, scrolling=True)

    st.divider()
    _render_windows_scheduler_guide()

    runs = list_alert_runs(limit=10)
    if runs:
        st.subheader("Recent Alert Runs")
        rows = [
            {
                "Time": _fmt_ts(r.ran_at),
                "Mode": "Dry Run" if r.dry_run else "Live",
                "Alerts Checked": r.searches_checked,
                "New Jobs": r.new_jobs_found,
                "Email Sent": "✅ Yes" if r.email_sent else "—",
                "Summary": r.summary,
            }
            for r in runs
        ]
        st.dataframe(rows, hide_index=True, width="stretch")


main()
