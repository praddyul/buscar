"""Resume page: upload a PDF or paste text, inspect extracted skills, and save for match scoring."""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from jobpilot.llm import LLMError
from jobpilot.resume import (
    ResumeError,
    SavedResume,
    delete_resume,
    extract_text_from_pdf,
    load_resume,
    parse_resume_profile,
    save_resume,
)


def _render_profile(saved: SavedResume) -> None:
    p = saved.profile
    updated = datetime.fromtimestamp(saved.updated_at).strftime("%d %b %Y, %I:%M %p")

    with st.container(border=True):
        top_l, top_r = st.columns([4, 1])
        with top_l:
            st.subheader(f"{p.name} — {p.headline}")
            exp_label = "Fresher (0 yrs)" if p.years_experience == 0 else f"{p.years_experience:g} yrs experience"
            locs = ", ".join(p.locations) if p.locations else "India"
            st.caption(f"📁 {saved.filename} · 💼 {exp_label} · 📍 {locs} · Saved {updated}")
        with top_r:
            if st.button("🗑️ Delete resume", width="stretch"):
                delete_resume()
                st.toast("Saved resume deleted.")
                st.rerun()

        st.write(p.summary)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("**Extracted skills**")
            if p.skills:
                st.markdown(" ".join(f"`{skill}`" for skill in p.skills))
            else:
                st.caption("No skills detected.")

        with col2:
            st.markdown("**Target roles**")
            if p.target_roles:
                for role in p.target_roles:
                    st.markdown(f"- {role}")
            else:
                st.caption("No target roles detected.")

        with st.expander("View extracted resume text"):
            st.text(saved.raw_text)

    if p.target_roles:
        loc_hint = f" in {p.locations[0]}" if p.locations else ""
        st.info(
            f'💡 **Ready to match!** Head back to the Chat page and try: '
            f'`"Find jobs matching my resume{loc_hint}, posted this week"` — '
            f"every job card will get a 0–100 AI match score."
        )
        st.page_link("pages/0_Chat.py", label="← Back to Job Search Chat", icon="🧭")


def main() -> None:
    st.header("📄 Your Resume & Match Profile")
    st.caption(
        "Upload your PDF resume (or paste text). Buscar extracts your skills once and uses them "
        "to score every search result from 0 to 100 in a single batched Gemini call."
    )

    saved = load_resume()
    if saved:
        _render_profile(saved)
        st.divider()
        st.subheader("Replace saved resume")

    tab_pdf, tab_text = st.tabs(["Upload PDF", "Paste Resume Text"])

    with tab_pdf:
        uploaded = st.file_uploader(
            "Choose a PDF resume",
            type=["pdf"],
            help="Text-based PDFs work best (exported from Word, Google Docs, LaTeX, or Canva).",
        )
        if st.button("✨ Analyze & Save PDF", type="primary", disabled=uploaded is None):
            with st.spinner("Reading PDF and extracting skills with Gemini..."):
                try:
                    raw_text = extract_text_from_pdf(uploaded.getvalue())
                    profile, model_used = parse_resume_profile(raw_text)
                    save_resume(raw_text, profile, filename=uploaded.name)
                except (ResumeError, LLMError) as e:
                    st.error(str(e))
                else:
                    st.success(f"Resume analyzed with `{model_used}` and saved!")
                    st.rerun()

    with tab_text:
        pasted = st.text_area(
            "Paste your resume text here",
            height=260,
            placeholder=(
                "Paste your education, skills, projects, and experience...\n\n"
                "Example:\n"
                "Aisha Khan — B.Tech CSE 2026, Hyderabad\n"
                "Skills: React, TypeScript, Next.js, Tailwind CSS, Python, FastAPI, SQL, Git\n"
                "Projects: Built a real-time job tracker with React and Supabase..."
            ),
        )
        if st.button("✨ Analyze & Save Text", type="primary", disabled=len(pasted.strip()) < 40):
            with st.spinner("Extracting skills with Gemini..."):
                try:
                    profile, model_used = parse_resume_profile(pasted)
                    save_resume(pasted, profile, filename="pasted_resume.txt")
                except (ResumeError, LLMError) as e:
                    st.error(str(e))
                else:
                    st.success(f"Resume analyzed with `{model_used}` and saved!")
                    st.rerun()


main()
