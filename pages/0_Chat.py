"""Job Search Chat page (Phases 2–4: conversational search, resume match scores, cover letters & tips)."""
from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from jobpilot import config
from jobpilot.agent import AgentTurn, JobAgent
from jobpilot.alerts import create_saved_search, list_saved_searches
from jobpilot.db import (
    STATUS_ICONS,
    application_stats,
    get_tracked_status_map,
    save_application,
)
from jobpilot.llm import LLMError
from jobpilot.models import Job, SearchQuery
from jobpilot.providers import all_providers
from jobpilot.resume import (
    JobMatch,
    SavedResume,
    format_resume_for_agent,
    load_resume,
    score_jobs_against_resume,
)
from jobpilot.search import SearchResult
from jobpilot.writer import (
    CoverLetterDraft,
    TailoredResumeTips,
    Tone,
    generate_cover_letter,
    generate_resume_tips,
)

EXAMPLE_PROMPTS = [
    "remote React jobs, fresher, posted this week",
    "Python developer in Hyderabad, posted this week",
    "Data analyst jobs in Bengaluru, 0-2 years",
    "Find jobs matching my resume, posted this week",
]

TONE_LABELS: dict[Tone, str] = {
    "concise": "Concise & Direct",
    "warm": "Warm & Personable",
    "formal": "Formal",
}


def _relative_date(dt: datetime | None) -> str:
    if not dt:
        return "Date unknown"
    now = datetime.now(timezone.utc)
    dt_utc = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    days = max(0, (now - dt_utc).days)
    if days == 0:
        return "Today"
    if days == 1:
        return "Yesterday"
    if days < 7:
        return f"{days} days ago"
    return dt_utc.strftime("%d %b %Y")


def _format_query_badge(
    q: SearchQuery,
    res: SearchResult,
    model_used: str,
    score_source: str = "",
) -> str:
    parts = [f'Query: "{q.keywords}"']
    if q.location:
        parts.append(f"Location: {q.location}")
    if q.remote_only:
        parts.append("Remote only")
    if q.date_posted != "any":
        parts.append(f"Posted: {q.date_posted}")
    src = ", ".join(res.sources_used) or "none"
    if res.from_cache:
        src += " (cached)"
    parts.append(f"Sources: {src}")
    if model_used:
        parts.append(f"Chat: {model_used}")
    if score_source:
        parts.append(f"Match: {score_source}")
    return " · ".join(parts)


def _score_badge(match: JobMatch) -> str:
    if match.score >= 80:
        icon = "🟢"
    elif match.score >= 60:
        icon = "🟡"
    elif match.score >= 40:
        icon = "🟠"
    else:
        icon = "🔴"
    return f"{icon} **{match.score}% · {match.verdict}**"


def _safe_filename(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")
    return (cleaned[:40] or "job").lower()


def _render_cover_letter_panel(
    card_key: str,
    job: Job,
    resume: SavedResume,
) -> None:
    tone_key = f"tone_{card_key}"
    top_l, top_mid, top_r = st.columns([2.2, 1.3, 0.9])
    with top_l:
        tone: Tone = st.selectbox(
            "Tone",
            options=["concise", "warm", "formal"],
            format_func=lambda t: TONE_LABELS[t],
            key=tone_key,
            label_visibility="collapsed",
        )
    with top_mid:
        regen = st.button("🔄 Regenerate", key=f"regen_cl_{card_key}", width="stretch")
    with top_r:
        if st.button("✕ Close", key=f"close_cl_{card_key}", width="stretch"):
            st.session_state.writer_panel.pop(card_key, None)
            st.rerun()

    cache_key = (resume.content_hash, job.id, tone)
    ver_key = f"cl_ver_{card_key}_{tone}"
    if regen or cache_key not in st.session_state.cover_letters:
        with st.spinner(f"Drafting {TONE_LABELS[tone].lower()} cover letter for {job.company}..."):
            try:
                draft, src = generate_cover_letter(
                    job,
                    resume,
                    tone=tone,
                    use_cache=not regen,
                )
            except LLMError as e:
                st.error(f"Could not generate cover letter: {e}")
                return
            st.session_state.cover_letters[cache_key] = (draft, src)
            if regen:
                st.session_state[ver_key] = st.session_state.get(ver_key, 0) + 1

    draft, src = st.session_state.cover_letters[cache_key]
    words = len(draft.cover_letter.split())
    st.caption(f"✍️ **Cover Letter** · {TONE_LABELS[tone]} · {words} words · via `{src}`")

    st.markdown("**Email / Application Subject**")
    st.code(draft.subject_line, language=None)

    ver = st.session_state.get(ver_key, 0)
    edited_letter = st.text_area(
        "Cover Letter (edit if you like, then copy or download)",
        value=draft.cover_letter,
        height=230,
        key=f"cl_text_{card_key}_{tone}_{ver}",
    )

    dl_content = f"Subject: {draft.subject_line}\n\n{edited_letter}\n\n---\nShort Recruiter DM:\n{draft.recruiter_dm}\n"
    st.download_button(
        "⬇️ Download Cover Letter (.txt)",
        data=dl_content,
        file_name=f"cover_letter_{_safe_filename(job.company)}.txt",
        mime="text/plain",
        key=f"dl_cl_{card_key}_{tone}",
    )

    st.markdown("**Short Recruiter / LinkedIn DM** *(click copy icon on the right)*")
    st.code(draft.recruiter_dm, language=None)


def _render_resume_tips_panel(
    card_key: str,
    job: Job,
    resume: SavedResume,
) -> None:
    top_l, top_mid, top_r = st.columns([2.2, 1.3, 0.9])
    with top_l:
        st.markdown(f"**🛠️ Tailored Resume Tips for {job.company}**")
    with top_mid:
        regen = st.button("🔄 Regenerate", key=f"regen_tips_{card_key}", width="stretch")
    with top_r:
        if st.button("✕ Close", key=f"close_tips_{card_key}", width="stretch"):
            st.session_state.writer_panel.pop(card_key, None)
            st.rerun()

    cache_key = (resume.content_hash, job.id)
    if regen or cache_key not in st.session_state.resume_tips:
        with st.spinner(f"Analyzing resume tweaks for {job.title}..."):
            try:
                tips, src = generate_resume_tips(job, resume, use_cache=not regen)
            except LLMError as e:
                st.error(f"Could not generate resume tips: {e}")
                return
            st.session_state.resume_tips[cache_key] = (tips, src)

    tips, src = st.session_state.resume_tips[cache_key]
    st.caption(f"Tailored to `{resume.filename}` · via `{src}`")

    st.info(f"**Suggested Headline:** {tips.headline_tweak}")

    if tips.keywords_to_highlight:
        st.markdown("**ATS Keywords to Highlight (backed by your resume)**")
        st.markdown(" ".join(f"`{kw}`" for kw in tips.keywords_to_highlight))

    if tips.bullet_rewrites:
        st.markdown("**Resume Bullet Upgrades**")
        for b in tips.bullet_rewrites:
            st.markdown(f"- **{b.focus_area}** — *{b.why}*")
            st.code(b.suggested_bullet, language=None)

    col_g, col_i = st.columns(2)
    with col_g:
        if tips.gaps_to_address:
            st.markdown("**Honest Gaps & How to Frame Them**")
            for gap in tips.gaps_to_address:
                st.markdown(f"- {gap}")
    with col_i:
        if tips.interview_focus:
            st.markdown("**Likely Screening / Interview Focus**")
            for topic in tips.interview_focus:
                st.markdown(f"- {topic}")


def _render_job_card(
    turn_idx: int,
    index: int,
    job: Job,
    match: JobMatch | None = None,
    resume: SavedResume | None = None,
    tracked_status: str | None = None,
) -> None:
    card_key = f"{turn_idx}_{index}_{job.id}"
    with st.container(border=True):
        top_left, top_right = st.columns([5, 1.3])
        with top_left:
            title_line = f"**{index}. {job.title}**"
            if match:
                title_line += f"  —  {_score_badge(match)}"
            if tracked_status:
                title_line += f"  ·  `{STATUS_ICONS.get(tracked_status, '📌')} {tracked_status}`"
            st.markdown(title_line)

            badges = [f"**{job.company}**", job.location]
            if job.is_remote:
                badges.append("🏠 Remote")
            badges.append(f"🕒 {_relative_date(job.posted_at)}")
            via = f"{job.publisher} via {job.source}" if job.publisher else job.source
            if job.also_on:
                via += f" (+ {', '.join(job.also_on)})"
            badges.append(f"📌 {via}")
            st.caption(" · ".join(badges))

            meta = [f"💰 {job.salary_text()}"]
            if job.employment_type:
                meta.append(job.employment_type.replace("_", " ").title())
            st.caption(" · ".join(meta))

            if match:
                st.markdown(f"*{match.reason}*")
                skill_bits = []
                if match.matching_skills:
                    skill_bits.append("✅ **Matches:** " + ", ".join(match.matching_skills))
                if match.missing_skills:
                    skill_bits.append("⚠️ **Gaps:** " + ", ".join(match.missing_skills))
                if skill_bits:
                    st.caption("   |   ".join(skill_bits))

        with top_right:
            if job.apply_url:
                st.link_button("Apply ↗", job.apply_url, width="stretch", type="primary")
            else:
                st.button("No link", disabled=True, width="stretch", key=f"nolink_{card_key}")

            match_score = match.score if match else None
            if tracked_status is None:
                if st.button("🔖 Save", key=f"save_{card_key}", width="stretch"):
                    save_application(job, status="Saved", match_score=match_score)
                    st.toast(f"Saved {job.title} @ {job.company}")
                    st.rerun()
            elif tracked_status == "Saved":
                if st.button("📤 Mark Applied", key=f"applied_{card_key}", width="stretch"):
                    save_application(job, status="Applied", match_score=match_score)
                    st.toast(f"Marked {job.company} as Applied!")
                    st.rerun()
            else:
                st.button(
                    f"{STATUS_ICONS.get(tracked_status, '📌')} {tracked_status}",
                    key=f"tracked_{card_key}",
                    disabled=True,
                    width="stretch",
                )

        if job.description:
            with st.expander("View job description"):
                st.write(job.description)

        if resume:
            act_1, act_2, _ = st.columns([1.5, 1.5, 4])
            with act_1:
                if st.button("✍️ Cover Letter", key=f"btn_cl_{card_key}", width="stretch"):
                    st.session_state.writer_panel[card_key] = "cover_letter"
            with act_2:
                if st.button("🛠️ Resume Tips", key=f"btn_tips_{card_key}", width="stretch"):
                    st.session_state.writer_panel[card_key] = "resume_tips"

            active_panel = st.session_state.writer_panel.get(card_key)
            if active_panel == "cover_letter":
                with st.container(border=True):
                    _render_cover_letter_panel(card_key, job, resume)
            elif active_panel == "resume_tips":
                with st.container(border=True):
                    _render_resume_tips_panel(card_key, job, resume)


def _score_turn_jobs(
    msg: dict,
    resume: SavedResume,
    *,
    use_cache: bool,
) -> None:
    turn: AgentTurn = msg["turn"]
    if not turn.jobs:
        return
    matches, score_source = score_jobs_against_resume(turn.jobs, resume, use_cache=use_cache)
    msg["matches"] = matches
    msg["match_resume_hash"] = resume.content_hash
    msg["score_source"] = score_source


def _render_search_results(
    turn_idx: int,
    msg: dict,
    resume: SavedResume | None,
    tracked_map: dict[str, str],
    *,
    use_cache: bool,
) -> None:
    turn: AgentTurn = msg["turn"]
    matches: dict[str, JobMatch] = {}
    score_source = ""
    if resume and msg.get("match_resume_hash") == resume.content_hash:
        matches = msg.get("matches") or {}
        score_source = msg.get("score_source") or ""

    if turn.query and turn.search_result:
        q_col, alert_col = st.columns([4.5, 1.5])
        q_col.caption(_format_query_badge(turn.query, turn.search_result, turn.model_used, score_source))
        if alert_col.button("🔔 Save as Daily Alert", key=f"save_alert_{turn_idx}", width="stretch"):
            q = turn.query
            alert_name = f"{q.keywords} ({q.location})" if q.location else q.keywords
            if q.remote_only and "remote" not in alert_name.lower():
                alert_name = f"Remote {alert_name}"
            create_saved_search(
                name=alert_name,
                keywords=q.keywords,
                location=q.location,
                remote_only=q.remote_only,
                date_posted="3days" if q.date_posted == "any" else q.date_posted,
            )
            st.toast(f"Saved daily alert: {alert_name}!")
        real_errors = {
            k: v for k, v in turn.search_result.errors.items() if v != "not implemented yet"
        }
        if real_errors:
            with st.expander("⚠️ Source notices"):
                for name, err_msg in real_errors.items():
                    st.warning(f"**{name}**: {err_msg}")

    if not turn.jobs:
        return

    if resume and not matches:
        if st.button(
            f"🎯 Score these {len(turn.jobs)} jobs against my resume",
            key=f"score_btn_{turn_idx}",
        ):
            with st.spinner("Scoring jobs against your resume in one batched call..."):
                try:
                    _score_turn_jobs(msg, resume, use_cache=use_cache)
                except LLMError as e:
                    st.error(f"Could not score jobs: {e}")
                else:
                    st.rerun()

    if not resume:
        st.caption(
            "💡 Upload your resume in the sidebar to unlock AI match scores, "
            "1-click cover letters, and tailored resume tips."
        )

    ordered_jobs = list(turn.jobs)
    if matches:
        ordered_jobs.sort(key=lambda j: matches[j.id].score if j.id in matches else -1, reverse=True)

    for i, job in enumerate(ordered_jobs, 1):
        _render_job_card(
            turn_idx,
            i,
            job,
            matches.get(job.id),
            resume=resume,
            tracked_status=tracked_map.get(job.id),
        )


def _init_state() -> None:
    if "agent" not in st.session_state:
        st.session_state.agent = JobAgent()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "writer_panel" not in st.session_state:
        st.session_state.writer_panel = {}
    if "cover_letters" not in st.session_state:
        st.session_state.cover_letters = {}
    if "resume_tips" not in st.session_state:
        st.session_state.resume_tips = {}


def _render_sidebar(resume: SavedResume | None) -> tuple[bool, bool]:
    with st.sidebar:
        st.title("🧭 Buscar")
        st.caption("All-in-one job search for India")

        st.subheader("Resume Matcher")
        if resume:
            st.success(f"📄 **{resume.profile.headline}**", icon="✅")
            st.caption(f"{len(resume.profile.skills)} skills extracted · {resume.filename}")
            auto_score = st.toggle(
                "Auto-score search results",
                value=True,
                help="Ranks jobs 0–100 against your resume in a single batched Gemini call.",
            )
            st.page_link("pages/1_Resume.py", label="View / update resume", icon="📄")
        else:
            st.info("Upload your resume to get 0–100 match scores on every job.")
            st.page_link("pages/1_Resume.py", label="Upload Resume →", icon="📄")
            auto_score = False

        st.divider()
        stats = application_stats()
        st.subheader("Application Tracker")
        if stats["total"]:
            st.caption(
                f"📋 **{stats['total']} tracked** · "
                f"🔖 {stats['Saved']} · 📤 {stats['Applied']} · 🎯 {stats['Interview']}"
            )
        else:
            st.caption("Click **🔖 Save** on any job card to start tracking.")
        st.page_link("pages/2_Tracker.py", label="Open Tracker →", icon="📋")

        active_alerts = len(list_saved_searches(enabled_only=True))
        st.caption(
            f"🔔 **{active_alerts} active email alert(s)**"
            if active_alerts
            else "🔔 Set up daily email alerts for new jobs."
        )
        st.page_link("pages/3_Alerts.py", label="Manage Daily Alerts →", icon="🔔")

        st.divider()
        st.subheader("Sources & AI")
        keys = config.check_keys()
        st.write(f"{'✅' if keys['GEMINI_API_KEY'] else '❌'} **Gemini AI** (`{config.GEMINI_MODEL}`)")
        if st.session_state.agent.last_model and st.session_state.agent.last_model != config.GEMINI_MODEL:
            st.caption(f"↪ Fallback active: `{st.session_state.agent.last_model}`")

        for provider in all_providers():
            status = "✅" if provider.is_configured() else "❌"
            st.write(f"{status} **{provider.name.title()}**")

        use_cache = not st.toggle(
            "Fresh search (bypass 6h cache)",
            value=False,
            help="Turn on to force live API calls instead of cached results.",
        )

        st.divider()
        st.subheader("Try a search")
        for sample in EXAMPLE_PROMPTS:
            if st.button(sample, width="stretch"):
                st.session_state.pending_prompt = sample

        st.divider()
        if st.button("🗑️ Clear chat", width="stretch"):
            st.session_state.agent.reset()
            st.session_state.messages = []
            st.session_state.writer_panel = {}
            st.rerun()

        st.caption("Buscar · Search · Resume Match · Cover Letters · Tracker · Daily Alerts")
    return use_cache, auto_score


def main() -> None:
    _init_state()
    resume = load_resume()
    tracked_map = get_tracked_status_map()
    use_cache, auto_score = _render_sidebar(resume)

    st.header("Find jobs in one place")
    st.caption(
        "Ask in plain English — mention role, skills, city, remote, or when it was posted. "
        "Upload your resume in the sidebar to rank every result by match score."
    )

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg["role"] == "assistant" and msg.get("turn") is not None:
                _render_search_results(idx, msg, resume, tracked_map, use_cache=use_cache)

    user_input = st.chat_input("e.g. remote React jobs, fresher, posted this week")
    if not user_input and st.session_state.pending_prompt:
        user_input = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_input:
        st.session_state.messages.append({"role": "user", "text": user_input, "turn": None})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching jobs across sources..."):
                try:
                    turn = st.session_state.agent.chat(
                        user_input,
                        use_cache=use_cache,
                        resume_context=format_resume_for_agent(resume),
                    )
                except LLMError as e:
                    st.error(f"AI error: {e}")
                    return

            assistant_msg: dict = {
                "role": "assistant",
                "text": turn.reply,
                "turn": turn,
                "matches": {},
                "match_resume_hash": None,
                "score_source": "",
            }

            if resume and auto_score and turn.jobs:
                with st.spinner(f"Scoring {len(turn.jobs)} jobs against your resume..."):
                    try:
                        _score_turn_jobs(assistant_msg, resume, use_cache=use_cache)
                    except LLMError as e:
                        st.warning(f"Jobs loaded, but resume scoring failed: {e}")

            st.markdown(turn.reply)
            turn_idx = len(st.session_state.messages)
            _render_search_results(turn_idx, assistant_msg, resume, tracked_map, use_cache=use_cache)
            st.session_state.messages.append(assistant_msg)


main()
