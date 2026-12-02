
import streamlit as st
import pandas as pd
from pathlib import Path

from src.ingestion.feedback import save_rejection_feedback
from src.ingestion.pipeline import run_ingestion
from src.llm.feedback_interpreter import interpret_rejection_feedback


def render_review_section(result):
    """Render dataset approval, rejection and feedback workflow."""

    raw_df = result["dataframe"]
    cleaned_df = result["cleaned_dataframe"]

    detected_industry = result["industry_result"]["industry"]

    st.divider()
    st.header("Data Review and Approval")

    col1, col2 = st.columns(2)

    col1.metric("Original Records", len(raw_df))
    col2.metric("Cleaned Records", len(cleaned_df))

    # CASE 1: Waiting for user decision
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

    # CASE 2: Dataset approved
    elif st.session_state["approved"]:

        st.success(
            "Dataset approved successfully! "
            "Business analytics are now unlocked."
        )

    # CASE 3: Dataset rejected
    elif st.session_state["rejected"]:

        st.error(
            "Dataset rejected. Help us understand "
            "what needs to be corrected."
        )

        # Collect rejection feedback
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

            # PROCESS FEEDBACK USING NLP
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

                        # Check whether clarification is required
                        if interpretation.get(
                            "requires_clarification",
                            False
                        ):

                            st.warning(
                                "Cognivis needs more information "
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
                                Path(result["file_name"]).name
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

            # DISPLAY NLP INTERPRETATION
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
