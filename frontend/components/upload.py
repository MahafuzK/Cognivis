
import streamlit as st
import pandas as pd

from frontend.utils.api_client import upload_dataset
from frontend.utils.session_state import reset_review_state


def render_upload_section():
    """Render dataset upload through the FastAPI backend."""

    uploaded_file = st.file_uploader(
        "Upload your business dataset",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        if st.button("Analyze Dataset", type="primary"):

            try:
                with st.spinner(
                    "Uploading and analyzing your dataset..."
                ):

                    api_result = upload_dataset(uploaded_file)

                    if api_result.get("status") != "success":
                        raise ValueError(
                            "Dataset ingestion was unsuccessful."
                        )

                    # Reconstruct DataFrames from API response.
                    original_df = pd.DataFrame(
                        api_result["dataframe"]
                    )

                    cleaned_df = pd.DataFrame(
                        api_result["cleaned_dataframe"]
                    )

                    # Preserve the structure expected by
                    # existing Streamlit components.
                    result = {
                        "file_name": api_result["file_name"],
                        "dataframe": original_df,
                        "cleaned_dataframe": cleaned_df,
                        "industry_result": api_result["industry"],
                        "profile": api_result["profile"],
                        "classifications": api_result["classifications"],
                        "cleaning_report": api_result["cleaning_report"],
                        "correction_report": api_result["correction_report"],
                        "eda_results": api_result["eda_results"],
                        "business_insights": api_result["business_insights"],
                        "industry_analytics": api_result["industry_analytics"],
                        "review": api_result["review"]
                    }

                st.session_state["result"] = result

                reset_review_state()

                st.success(
                    "Dataset uploaded and analyzed successfully!"
                )

                st.rerun()

            except Exception as error:
                st.error(
                    f"Unable to process dataset: {error}"
                )
