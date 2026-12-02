
import streamlit as st
from pathlib import Path

from src.ingestion.pipeline import run_ingestion
from frontend.utils.session_state import reset_review_state


def render_upload_section():
    """Render dataset upload and ingestion workflow."""

    uploaded_file = st.file_uploader(
        "Upload your business dataset",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        if st.button("Analyze Dataset", type="primary"):

            try:
                upload_path = (
                    Path("data/raw") /
                    Path(uploaded_file.name).name
                )

                upload_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                upload_path.write_bytes(
                    uploaded_file.getvalue()
                )

                with st.spinner("Analyzing your dataset..."):
                    result = run_ingestion(upload_path)

                st.session_state["result"] = result

                reset_review_state()

                st.success("Dataset analyzed successfully!")

                st.rerun()

            except Exception as error:
                st.error(
                    f"Unable to process dataset: {error}"
                )
