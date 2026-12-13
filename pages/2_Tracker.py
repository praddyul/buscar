"""Application Tracker page (Phase 5): track saved/applied/interview/offer jobs with st.data_editor + pipeline board."""
from __future__ import annotations

import csv
import io
from datetime import date

import streamlit as st

from jobpilot.db import (
    APPLICATION_STATUSES,
    STATUS_ICONS,
    TrackedApplication,
    add_manual_application,
    application_stats,
    delete_application,
    list_applications,
    update_application,
)

PIPELINE_STAGES = ("Saved", "Applied", "Interview", "Offer")
NEXT_STAGE: dict[str, str] = {
    "Saved": "Applied",
    "Applied": "Interview",
    "Interview": "Offer",
}


def _to_csv(apps: list[TrackedApplication]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["Title", "Company", "Status", "Match %", "Location", "Salary", "Applied Date", "Next Step", "Notes", "Source", "Apply URL"]
    )
    for a in apps:
        writer.writerow(
            [
                a.title,
                a.company,
                a.status,
                "" if a.match_score is None else a.match_score,
                a.location,
                a.salary,
                a.applied_date,
                a.next_step,
                a.notes,
                a.source,
                a.apply_url,
            ]
        )
    return buf.getvalue()


def _render_kpis(stats: dict[str, int]) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Tracked", stats["total"])
    c2.metric("🔖 Saved", stats["Saved"])
    c3.metric("📤 Applied", stats["Applied"])
    c4.metric("🎯 Interviews", stats["Interview"])
    c5.metric("🎉 Offers", stats["Offer"])


def _render_manual_add_form() -> None:
    with st.expander("➕ Add an application manually (referrals, campus placements, LinkedIn...)"):
        with st.form("manual_add_form", clear_on_submit=True):
            r1_c1, r1_c2, r1_c3 = st.columns([2, 2, 1.3])
            title = r1_c1.text_input("Job Title *", placeholder="e.g. Frontend Developer (React)")
            company = r1_c2.text_input("Company *", placeholder="e.g. Swiggy")
            status = r1_c3.selectbox("Status", options=list(APPLICATION_STATUSES), index=0)

            r2_c1, r2_c2, r2_c3 = st.columns([1.5, 1.5, 2])
            location = r2_c1.text_input("Location", placeholder="e.g. Bengaluru / Remote")
            salary = r2_c2.text_input("Salary / CTC", placeholder="e.g. 6-8 LPA")
            apply_url = r2_c3.text_input("Job Link", placeholder="https://...")

            r3_c1, r3_c2 = st.columns([1.5, 3])
            next_step = r3_c1.text_input("Next Step", placeholder="e.g. Follow up with HR on Friday")
            notes = r3_c2.text_input("Notes", placeholder="Referral name, tech stack, interview rounds...")

            submitted = st.form_submit_button("Add to Tracker", type="primary")
            if submitted:
                try:
                    add_manual_application(
                        title=title,
                        company=company,
                        location=location,
                        apply_url=apply_url,
                        salary=salary or "Not disclosed",
                        status=status,
                        next_step=next_step,
                        notes=notes,
                    )
                except ValueError as e:
                    st.error(str(e))
                else:
                    st.toast(f"Added {title} @ {company}!")
                    st.rerun()


def _render_table_editor(apps: list[TrackedApplication]) -> None:
    if not apps:
        st.info("No applications match this filter yet.")
        return

    st.caption(
        "Edit **Status**, **Applied Date**, **Next Step**, **Salary**, or **Notes** right in the table, "
        "check **Delete?** to remove rows, then click **💾 Save Changes**."
    )

    by_id = {a.job_id: a for a in apps}
    rows = [
        {
            "job_id": a.job_id,
            "status": a.status,
            "title": a.title,
            "company": a.company,
            "match_score": a.match_score,
            "location": a.location,
            "salary": a.salary,
            "applied_date": a.applied_date,
            "next_step": a.next_step,
            "notes": a.notes,
            "apply_url": a.apply_url or None,
            "delete": False,
        }
        for a in apps
    ]

    edited_rows = st.data_editor(
        rows,
        key="tracker_editor",
        hide_index=True,
        width="stretch",
        column_order=[
            "status",
            "title",
            "company",
            "match_score",
            "applied_date",
            "next_step",
            "notes",
            "salary",
            "location",
            "apply_url",
            "delete",
        ],
        disabled=["job_id", "title", "company", "match_score", "location", "apply_url"],
        column_config={
            "status": st.column_config.SelectboxColumn(
                "Status",
                options=list(APPLICATION_STATUSES),
                required=True,
                width="small",
            ),
            "title": st.column_config.TextColumn("Role", width="medium"),
            "company": st.column_config.TextColumn("Company", width="small"),
            "match_score": st.column_config.ProgressColumn(
                "Match",
                min_value=0,
                max_value=100,
                format="%d%%",
                width="small",
            ),
            "applied_date": st.column_config.TextColumn(
                "Applied Date",
                help="YYYY-MM-DD (auto-filled when you change status to Applied)",
                width="small",
            ),
            "next_step": st.column_config.TextColumn("Next Step", width="medium"),
            "notes": st.column_config.TextColumn("Notes", width="large"),
            "salary": st.column_config.TextColumn("Salary", width="small"),
            "location": st.column_config.TextColumn("Location", width="small"),
            "apply_url": st.column_config.LinkColumn("Link", display_text="Open ↗", width="small"),
            "delete": st.column_config.CheckboxColumn("Delete?", default=False, width="small"),
        },
    )

    if st.button("💾 Save Changes", type="primary"):
        updated_count = 0
        deleted_count = 0
        for row in edited_rows:
            jid = row["job_id"]
            orig = by_id.get(jid)
            if not orig:
                continue

            if row.get("delete"):
                if delete_application(jid):
                    deleted_count += 1
                continue

            new_status = row.get("status") or orig.status
            new_applied = (row.get("applied_date") or "").strip()
            new_next = (row.get("next_step") or "").strip()
            new_notes = (row.get("notes") or "").strip()
            new_salary = (row.get("salary") or "").strip() or "Not disclosed"

            changed = (
                new_status != orig.status
                or new_applied != orig.applied_date
                or new_next != orig.next_step
                or new_notes != orig.notes
                or new_salary != orig.salary
            )
            if changed:
                update_application(
                    jid,
                    status=new_status,
                    applied_date=new_applied,
                    next_step=new_next,
                    notes=new_notes,
                    salary=new_salary,
                )
                updated_count += 1

        if updated_count or deleted_count:
            parts = []
            if updated_count:
                parts.append(f"updated {updated_count}")
            if deleted_count:
                parts.append(f"deleted {deleted_count}")
            st.toast("Tracker saved: " + ", ".join(parts) + ".")
            st.rerun()
        else:
            st.info("No changes to save.")


def _render_pipeline_board(apps: list[TrackedApplication]) -> None:
    cols = st.columns(len(PIPELINE_STAGES))
    for col, stage in zip(cols, PIPELINE_STAGES):
        stage_apps = [a for a in apps if a.status == stage]
        with col:
            st.subheader(f"{STATUS_ICONS[stage]} {stage} ({len(stage_apps)})")
            if not stage_apps:
                st.caption("Empty")
                continue

            for app in stage_apps:
                with st.container(border=True):
                    st.markdown(f"**{app.title}**")
                    meta = f"{app.company}"
                    if app.match_score is not None:
                        meta += f" · 🎯 {app.match_score}%"
                    st.caption(meta)
                    if app.applied_date:
                        st.caption(f"Applied: {app.applied_date}")
                    if app.next_step:
                        st.caption(f"Next: {app.next_step}")

                    btn_row = st.columns([1.4, 1])
                    next_stage = NEXT_STAGE.get(stage)
                    if next_stage:
                        if btn_row[0].button(
                            f"→ {next_stage}",
                            key=f"adv_{stage}_{app.job_id}",
                            width="stretch",
                        ):
                            update_application(app.job_id, status=next_stage)
                            st.toast(f"Moved {app.company} to {next_stage}")
                            st.rerun()
                    if app.apply_url:
                        btn_row[1].link_button("↗", app.apply_url, width="stretch")

    closed = [a for a in apps if a.status in ("Rejected", "Ghosted")]
    if closed:
        with st.expander(f"Closed / Inactive ({len(closed)})"):
            for app in closed:
                st.caption(
                    f"{STATUS_ICONS.get(app.status, '')} **{app.status}** — {app.title} @ {app.company}"
                    + (f" · {app.notes}" if app.notes else "")
                )


def main() -> None:
    st.header("📋 Application Tracker")
    st.caption("Keep every saved role, application date, interview stage, and note in one place.")

    stats = application_stats()
    _render_kpis(stats)
    st.divider()

    _render_manual_add_form()

    if stats["total"] == 0:
        st.info(
            "Your tracker is empty right now. Head to **Job Search** and click **🔖 Save** on any job card, "
            "or add a role manually above!"
        )
        st.page_link("pages/0_Chat.py", label="← Go to Job Search", icon="🧭")
        return

    # Filter bar + CSV export
    f1, f2, f3 = st.columns([1.4, 2.6, 1.2])
    status_filter = f1.selectbox("Filter by status", options=["All", *APPLICATION_STATUSES])
    search_text = f2.text_input("Search company, role, or notes", placeholder="Type to filter...")

    all_apps = list_applications()
    filtered_apps = list_applications(status=status_filter, search=search_text)

    with f3:
        st.write("")  # vertical align with inputs
        st.download_button(
            "⬇️ Export CSV",
            data=_to_csv(filtered_apps),
            file_name=f"buscar_applications_{date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
        )

    tab_table, tab_board = st.tabs(["📋 Table Editor", "🗂️ Pipeline Board"])
    with tab_table:
        _render_table_editor(filtered_apps)
    with tab_board:
        _render_pipeline_board(all_apps if status_filter == "All" and not search_text else filtered_apps)


main()
