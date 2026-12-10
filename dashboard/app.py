"""Entry point of the dashboard: two pages, results and a what-if simulator.

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` puts dashboard/ on the path, not the repo root
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Medicare Exclusion Risk", layout="wide")
st.navigation([
    st.Page("results.py", title="Evaluation results", default=True),
    st.Page("simulator_page.py", title="Simulator (Beta)"),
]).run()
