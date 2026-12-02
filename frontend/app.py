
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from src.ingestion.pipeline import run_ingestion
from src.ingestion.feedback import save_rejection_feedback
from src.llm.feedback_interpreter import interpret_rejection_feedback


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ChurnIQ",
    page_icon="📊",
    layout="wide"
)

st.title("📊 ChurnIQ")
st.subheader("Intelligent Business Data Platform")

st.write(
    "Upload your business dataset to discover patterns, "
    "understand your data and generate business insights."
)


# ==================================================
# 2. SESSION STATE INITIALIZATION
# ==================================================

defaults = {
    "result": None,
    "approved": False,
    "rejected": False,
    "rejection_reason": "",
    "feedback_saved": False,
    "feedback_processed": False,
    "feedback_interpretation": None,
    "correction_report": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_review_state():

    st.session_state["approved"] = False
    st.session_state["rejected"] = False
    st.session_state["rejection_reason"] = ""
    st.session_state["feedback_saved"] = False
    st.session_state["feedback_processed"] = False
    st.session_state["feedback_interpretation"] = None
    st.session_state["correction_report"] = []

    st.session_state.pop(
        "rejection_reason_input",
        None
    )


# ==================================================
# 3. DATASET UPLOAD
# ==================================================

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


# ==================================================
# 4. DISPLAY ANALYSIS RESULTS
# ==================================================

if st.session_state["result"] is not None:

    result = st.session_state["result"]

    if "industry_result" not in result:

        st.warning(
            "Your previous analysis is outdated. "
            "Please analyze the dataset again."
        )

    else:

        raw_df = result["dataframe"]
        cleaned_df = result["cleaned_dataframe"]

        profile = result["profile"]
        report = result["cleaning_report"]
        eda = result["eda_results"]

        industry_result = result["industry_result"]

        detected_industry = industry_result["industry"]
        confidence = industry_result["confidence"]


        # ==================================================
        # 5. INDUSTRY DETECTION
        # ==================================================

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


        # ==================================================
        # 6. DATASET OVERVIEW
        # ==================================================

        st.divider()
        st.header("Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Original Rows",
            profile["rows"]
        )

        col2.metric(
            "Columns",
            profile["columns"]
        )

        col3.metric(
            "Duplicates Removed",
            report["duplicates_removed"]
        )

        col4.metric(
            "Cleaned Rows",
            len(cleaned_df)
        )


        # ==================================================
        # 7. COLUMN CLASSIFICATION
        # ==================================================

        st.header("Column Classification")

        classification_df = pd.DataFrame([
            {
                "Column": column,
                "Category": details["category"],
                "Data Type": details["data_type"],
                "Confidence": details.get(
                    "confidence",
                    "unknown"
                )
            }
            for column, details
            in result["classifications"].items()
        ])

        st.dataframe(
            classification_df,
            use_container_width=True
        )


        # ==================================================
        # 8. DATA CLEANING REPORT
        # ==================================================

        st.header("Data Cleaning Report")

        st.json(report)


        # ==================================================
        # 9. CORRECTION REPORT
        # ==================================================

        if result.get("correction_report"):

            st.divider()
            st.header("Applied Correction Report")

            st.dataframe(
                pd.DataFrame(result["correction_report"]),
                use_container_width=True
            )


        # ==================================================
        # 10. CLEANED DATASET PREVIEW
        # ==================================================

        st.header("Cleaned Dataset Preview")

        st.caption(
            "Review the cleaned records before making "
            "your approval decision."
        )

        st.dataframe(
            cleaned_df.head(20),
            use_container_width=True
        )


        # ==================================================
        # 11. DATA REVIEW AND APPROVAL
        # ==================================================

        st.divider()

        st.header("Data Review and Approval")

        col1, col2 = st.columns(2)

        col1.metric(
            "Original Records",
            len(raw_df)
        )

        col2.metric(
            "Cleaned Records",
            len(cleaned_df)
        )


        # --------------------------------------------------
        # CASE 1: WAITING FOR USER DECISION
        # --------------------------------------------------

        if (
            not st.session_state["approved"]
            and not st.session_state["rejected"]
        ):

            st.info(
                "Review the dataset. Approve it to unlock analytics "
                "or reject it to request corrections."
            )

            approve_col, reject_col = st.columns(2)

            with approve_col:

                if st.button(
                    "Approve Dataset",
                    type="primary",
                    use_container_width=True
                ):

                    st.session_state["approved"] = True
                    st.session_state["rejected"] = False

                    st.rerun()

            with reject_col:

                if st.button(
                    "Reject Dataset",
                    type="secondary",
                    use_container_width=True
                ):

                    # Start a fresh feedback cycle
                    st.session_state["rejected"] = True
                    st.session_state["approved"] = False
                    st.session_state["rejection_reason"] = ""
                    st.session_state["feedback_saved"] = False
                    st.session_state["feedback_processed"] = False
                    st.session_state["feedback_interpretation"] = None

                    st.session_state.pop(
                        "rejection_reason_input",
                        None
                    )

                    st.rerun()


        # --------------------------------------------------
        # CASE 2: DATASET APPROVED
        # --------------------------------------------------

        elif st.session_state["approved"]:

            st.success(
                "Dataset approved successfully! "
                "Business analytics are now unlocked."
            )


        # --------------------------------------------------
        # CASE 3: DATASET REJECTED
        # --------------------------------------------------

        elif st.session_state["rejected"]:

            st.error(
                "Dataset rejected. Help us understand "
                "what needs to be corrected."
            )

            if not st.session_state["feedback_saved"]:

                rejection_reason = st.text_area(
                    "Why did you reject this dataset?",
                    placeholder=(
                        "Example: The last_recharge_date column "
                        "is incorrectly classified as usage. "
                        "Missing dates should not be filled "
                        "automatically."
                    ),
                    height=150,
                    key="rejection_reason_input"
                )

                if st.button(
                    "Submit Rejection Feedback",
                    type="primary"
                ):

                    if rejection_reason.strip():

                        try:

                            save_rejection_feedback(
                                dataset_name=result["file_name"],
                                industry=detected_industry,
                                rejection_reason=rejection_reason.strip()
                            )

                            st.session_state["rejection_reason"] = (
                                rejection_reason.strip()
                            )

                            st.session_state["feedback_saved"] = True

                            st.success(
                                "Your feedback has been saved!"
                            )

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Unable to save feedback: {error}"
                            )

                    else:

                        st.warning(
                            "Please explain why you rejected "
                            "the dataset."
                        )

            else:

                st.success(
                    "Your rejection feedback has been saved."
                )

                st.write("**Your feedback:**")

                st.info(
                    st.session_state["rejection_reason"]
                )


                # --------------------------------------------------
                # 11A. PROCESS FEEDBACK USING NLP
                # --------------------------------------------------

                if not st.session_state["feedback_processed"]:

                    if st.button(
                        "Process Feedback & Correct Dataset",
                        type="primary"
                    ):

                        try:

                            with st.spinner(
                                "Understanding your feedback using AI..."
                            ):

                                interpretation = (
                                    interpret_rejection_feedback(
                                        rejection_reason=(
                                            st.session_state[
                                                "rejection_reason"
                                            ]
                                        ),
                                        available_columns=list(
                                            raw_df.columns
                                        ),
                                        current_classifications=(
                                            result["classifications"]
                                        )
                                    )
                                )

                            st.session_state[
                                "feedback_interpretation"
                            ] = interpretation

                            # Stop if the user needs to clarify
                            if interpretation.get(
                                "requires_clarification",
                                False
                            ):

                                st.warning(
                                    "ChurnIQ needs more information "
                                    "before applying corrections."
                                )

                                st.session_state[
                                    "feedback_processed"
                                ] = False

                                st.rerun()

                            elif not interpretation.get("issues"):

                                st.warning(
                                    "No actionable corrections "
                                    "were identified in your feedback."
                                )

                                st.session_state[
                                    "feedback_processed"
                                ] = True

                                st.rerun()

                            else:

                                upload_path = (
                                    Path("data/raw") /
                                    result["file_name"]
                                )

                                with st.spinner(
                                    "Validating instructions and "
                                    "reprocessing the original dataset..."
                                ):

                                    corrected_result = run_ingestion(
                                        upload_path,
                                        correction_instructions=(
                                            interpretation
                                        )
                                    )

                                st.session_state["result"] = (
                                    corrected_result
                                )

                                st.session_state[
                                    "feedback_interpretation"
                                ] = interpretation

                                st.session_state[
                                    "correction_report"
                                ] = corrected_result.get(
                                    "correction_report",
                                    []
                                )

                                # Return to review, not approval
                                st.session_state["approved"] = False
                                st.session_state["rejected"] = False

                                st.session_state[
                                    "feedback_processed"
                                ] = True

                                st.success(
                                    "Corrections processed. "
                                    "Please review the revised dataset."
                                )

                                st.rerun()

                        except Exception as error:

                            st.error(
                                f"Unable to process feedback: {error}"
                            )


                # --------------------------------------------------
                # 11B. DISPLAY NLP INTERPRETATION
                # --------------------------------------------------

                interpretation = st.session_state[
                    "feedback_interpretation"
                ]

                if interpretation is not None:

                    st.subheader("AI Feedback Interpretation")

                    st.write(
                        interpretation.get("summary", "")
                    )

                    if interpretation.get(
                        "requires_clarification",
                        False
                    ):

                        st.warning(
                            interpretation.get(
                                "clarification_question",
                                "Please provide more information."
                            )
                        )

                    if interpretation.get("issues"):

                        st.write("Identified issues:")

                        st.dataframe(
                            pd.DataFrame(
                                interpretation["issues"]
                            ),
                            use_container_width=True
                        )

                if st.session_state["feedback_processed"]:

                    st.info(
                        "Feedback processing has finished. "
                        "Review the results above and the revised "
                        "dataset before making another decision."
                    )


        # ==================================================
        # 12. APPROVED ANALYTICS
        # ==================================================

        if st.session_state["approved"]:

            st.divider()

            st.header("Business Analytics")

            st.caption(
                "The following analysis is generated using "
                "your approved cleaned dataset."
            )


            # --------------------------------------------------
            # 12A. INDUSTRY-SPECIFIC BUSINESS KPIs
            # --------------------------------------------------

            st.subheader(
                "Industry-Specific Business KPIs"
            )

            industry_analytics = result["industry_analytics"]

            kpis = industry_analytics["kpis"]

            if kpis:

                columns = st.columns(
                    min(len(kpis), 4)
                )

                for index, (name, value) in enumerate(
                    kpis.items()
                ):

                    with columns[index % len(columns)]:

                        st.metric(
                            label=name.replace(
                                "_", " "
                            ).title(),
                            value=value
                        )

            else:

                st.info(
                    "No industry-specific KPIs could be "
                    "calculated from the available columns."
                )

            for message in industry_analytics["messages"]:

                st.caption(message)


            # --------------------------------------------------
            # 12B. NUMERICAL ANALYSIS
            # --------------------------------------------------

            st.divider()

            st.subheader("Numerical Analysis")

            if eda["numeric_summary"]:

                for column, stats in (
                    eda["numeric_summary"].items()
                ):

                    with st.expander(
                        f"Analysis: {column}"
                    ):

                        st.json(stats)

                        fig = px.histogram(
                            cleaned_df,
                            x=column,
                            title=f"Distribution of {column}"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

            else:

                st.info("No numerical columns found.")


            # --------------------------------------------------
            # 12C. CATEGORICAL ANALYSIS
            # --------------------------------------------------

            st.subheader("Categorical Analysis")

            if eda["categorical_summary"]:

                for column, stats in (
                    eda["categorical_summary"].items()
                ):

                    with st.expander(
                        f"Analysis: {column}"
                    ):

                        st.write(
                            "Most common:",
                            stats["most_common"]
                        )

                        st.write(
                            "Unique values:",
                            stats["unique_values"]
                        )

                        fig = px.bar(
                            x=list(
                                stats["value_counts"].keys()
                            ),
                            y=list(
                                stats["value_counts"].values()
                            ),
                            labels={
                                "x": column,
                                "y": "Count"
                            },
                            title=f"Distribution of {column}"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

            else:

                st.info(
                    "No categorical columns found."
                )


            # --------------------------------------------------
            # 12D. CORRELATION ANALYSIS
            # --------------------------------------------------

            st.subheader("Correlation Analysis")

            if eda["correlations"]:

                correlation_df = pd.DataFrame(
                    eda["correlations"]
                )

                fig = px.imshow(
                    correlation_df,
                    text_auto=True,
                    aspect="auto",
                    title="Feature Correlation Heatmap"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "Not enough numerical columns "
                    "for correlation analysis."
                )


            # --------------------------------------------------
            # 12E. AUTOMATIC BUSINESS INSIGHTS
            # --------------------------------------------------

            st.divider()

            st.header("Automatic Business Insights")

            insights = result["business_insights"]

            if insights:

                for insight in insights:

                    with st.container(border=True):

                        st.caption(
                            f"Category: "
                            f"{insight['type'].title()}"
                        )

                        st.markdown(
                            f"**{insight['column']}**"
                        )

                        st.write(
                            insight["message"]
                        )

            else:

                st.info(
                    "No significant patterns were detected "
                    "in the available data."
                )
