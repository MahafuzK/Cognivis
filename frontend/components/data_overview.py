
import streamlit as st
import pandas as pd


def render_data_overview(result):
    """Display industry detection and dataset overview."""

    # Check whether the analysis contains industry information
    if "industry_result" not in result:
        st.warning(
            "Your previous analysis is outdated. "
            "Please analyze the dataset again."
        )
        return

    raw_df = result["dataframe"]
    cleaned_df = result["cleaned_dataframe"]

    profile = result["profile"]
    report = result["cleaning_report"]

    industry_result = result["industry_result"]

    detected_industry = industry_result["industry"]
    confidence = industry_result["confidence"]

    # 1. Industry Detection
    st.divider()
    st.header("Industry Detection")

    if detected_industry != "unknown":

        st.success(
            f"Detected Industry: {detected_industry.title()}"
        )

        st.metric(
            "Detection Score",
            f"{confidence}%"
        )

    else:

        st.warning(
            "Industry could not be identified confidently. "
            "Please review the dataset."
        )

    # 2. Dataset Overview
    st.divider()
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Original Rows", profile["rows"])
    col2.metric("Columns", profile["columns"])

    col3.metric(
        "Duplicates Removed",
        report["duplicates_removed"]
    )

    col4.metric("Cleaned Rows", len(cleaned_df))

    # 3. Column Classification
    st.header("Column Classification")

    classification_df = pd.DataFrame([
        {
            "Column": column,
            "Category": details["category"],
            "Data Type": details["data_type"],
            "Confidence": details.get("confidence", "unknown")
        }
        for column, details in result["classifications"].items()
    ])

    st.dataframe(
        classification_df,
        use_container_width=True
    )

    # 4. Data Cleaning Report
    st.header("Data Cleaning Report")
    st.json(report)

    # 5. Correction Report
    if result.get("correction_report"):

        st.divider()
        st.header("Applied Correction Report")

        st.dataframe(
            pd.DataFrame(result["correction_report"]),
            use_container_width=True
        )

    # 6. Cleaned Dataset Preview
    st.header("Cleaned Dataset Preview")

    st.caption(
        "Review the cleaned records before making "
        "your approval decision."
    )

    st.dataframe(
        cleaned_df.head(20),
        use_container_width=True
    )
