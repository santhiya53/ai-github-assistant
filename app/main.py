"""Streamlit application entrypoint for the AI GitHub Repository Assistant."""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure project root is importable when executed as `streamlit run app/main.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.dashboard import render_dashboard  # noqa: E402


def main() -> None:
    """Configure Streamlit page settings and render the dashboard."""
    st.set_page_config(
        page_title="AI GitHub Repository Assistant",
        page_icon="🐙",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_dashboard()


if __name__ == "__main__":
    main()
