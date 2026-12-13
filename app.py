"""Buscar entrypoint — defines multipage navigation via Streamlit's st.navigation API.

Run locally:
    streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Buscar — All-in-One Job Search",
    page_icon="🧭",
    layout="wide",
)

pg = st.navigation(
    [
        st.Page("pages/0_Chat.py", title="Job Search", icon="🧭", default=True),
        st.Page("pages/1_Resume.py", title="Resume & Match", icon="📄"),
        st.Page("pages/2_Tracker.py", title="Application Tracker", icon="📋"),
        st.Page("pages/3_Alerts.py", title="Daily Alerts", icon="🔔"),
    ]
)
pg.run()
