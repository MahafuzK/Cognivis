
import streamlit as st


def initialize_session_state():
    """Initialize all Cognivis session-state variables."""

    defaults = {
        "result": None,
        "approved": False,
        "rejected": False,
        "rejection_reason": "",
        "feedback_saved": False,
        "feedback_processed": False,
        "feedback_interpretation": None,
        "correction_report": [],
        "ml_results": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_review_state():
    """Reset review and ML state after a new dataset analysis."""

    st.session_state["approved"] = False
    st.session_state["rejected"] = False
    st.session_state["rejection_reason"] = ""
    st.session_state["feedback_saved"] = False
    st.session_state["feedback_processed"] = False
    st.session_state["feedback_interpretation"] = None
    st.session_state["correction_report"] = []
    st.session_state["ml_results"] = None

    st.session_state.pop("rejection_reason_input", None)
