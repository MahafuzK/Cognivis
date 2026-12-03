
import hashlib

import pandas as pd
import streamlit as st

from src.assistant.assistant import CognivisAssistant


# --------------------------------------------------
# DATASET SIGNATURE
# --------------------------------------------------

def get_dataset_signature(dataframe):

    sample = pd.concat([
        dataframe.head(5),
        dataframe.tail(5)
    ])

    sample_hash = hashlib.md5(
        pd.util.hash_pandas_object(
            sample,
            index=True
        ).values.tobytes()
    ).hexdigest()

    return (
        dataframe.shape,
        tuple(dataframe.columns),
        sample_hash
    )


# --------------------------------------------------
# ASSISTANT INITIALIZATION
# --------------------------------------------------

def initialize_assistant(
    cleaned_df,
    ml_results=None,
    segmentation_results=None
):

    signature = get_dataset_signature(cleaned_df)

    existing_signature = st.session_state.get(
        "cognivis_dataset_signature"
    )

    if (
        "cognivis_assistant" not in st.session_state
        or existing_signature != signature
    ):

        st.session_state["cognivis_assistant"] = (
            CognivisAssistant(
                dataframe=cleaned_df,
                ml_results=ml_results,
                segmentation_results=segmentation_results
            )
        )

        st.session_state["cognivis_dataset_signature"] = signature

        st.session_state["cognivis_last_result"] = None

    return st.session_state["cognivis_assistant"]


# --------------------------------------------------
# CHART RENDERING
# --------------------------------------------------

def render_chart(data, chart_type="bar"):

    if not isinstance(data, list) or not data:
        st.info("No chart data is available.")
        return

    chart_df = pd.DataFrame(data)

    if chart_df.empty or chart_df.shape[1] < 2:
        st.info("Insufficient data to create a chart.")
        return

    # Identify numerical columns
    numeric_columns = chart_df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        st.info("No numerical values are available for plotting.")
        return

    # Use the first non-numerical column as the category.
    # If all columns are numerical, use the first column.
    category_columns = [
        col for col in chart_df.columns
        if col not in numeric_columns
    ]

    if category_columns:
        category_column = category_columns[0]
    else:
        category_column = chart_df.columns[0]
        numeric_columns = [
            col for col in numeric_columns
            if col != category_column
        ]

    if not numeric_columns:
        st.info("No numerical values are available for plotting.")
        return

    # Prepare chart data with categories as the index.
    plot_df = chart_df[
        [category_column] + numeric_columns
    ].copy()

    plot_df[category_column] = (
        plot_df[category_column]
        .fillna("Missing")
        .astype(str)
    )

    plot_df = plot_df.set_index(category_column)

    # Render the selected chart
    if chart_type == "line":

        st.line_chart(
            plot_df,
            use_container_width=True
        )

    elif chart_type == "area":

        st.area_chart(
            plot_df,
            use_container_width=True
        )

    else:

        st.bar_chart(
            plot_df,
            use_container_width=True
        )


# --------------------------------------------------
# RESULT DISPLAY
# --------------------------------------------------

def render_execution_result(result):

    if not isinstance(result, dict):
        return

    result_type = result.get("type")
    data = result.get("data")

    if data is None:
        return

    st.markdown("#### Analysis Results")

    if result_type == "table":

        if isinstance(data, list):

            st.dataframe(
                pd.DataFrame(data),
                use_container_width=True,
                hide_index=True
            )

        elif isinstance(data, dict):

            st.dataframe(
                pd.DataFrame(data),
                use_container_width=True
            )

    elif result_type == "matrix":

        st.dataframe(
            pd.DataFrame(data),
            use_container_width=True
        )

    elif result_type == "chart":

        chart_type = result.get(
            "chart_type",
            "bar"
        )

        render_chart(
            data=data,
            chart_type=chart_type
        )

        with st.expander("View underlying data"):

            st.dataframe(
                pd.DataFrame(data),
                use_container_width=True,
                hide_index=True
            )

    elif result_type == "text":

        st.write(data)


# --------------------------------------------------
# MAIN AI ASSISTANT PAGE
# --------------------------------------------------

def render_ai_assistant(
    cleaned_df,
    ml_results=None,
    segmentation_results=None
):

    st.title("🤖 AI Business Assistant")

    st.caption(
        "Ask questions about your business data "
        "and get answers backed by actual analysis."
    )

    st.divider()

    if cleaned_df is None or cleaned_df.empty:

        st.warning("No valid dataset is available.")
        return

    # Initialize assistant
    try:

        assistant = initialize_assistant(
            cleaned_df=cleaned_df,
            ml_results=ml_results,
            segmentation_results=segmentation_results
        )

    except Exception as error:

        st.error(
            "Unable to initialize the AI Assistant. "
            "Please check your API configuration."
        )

        st.caption(str(error))
        return

    # --------------------------------------------------
    # DATASET CONTEXT
    # --------------------------------------------------

    with st.expander("📊 Available Dataset Information"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Rows",
            f"{cleaned_df.shape[0]:,}"
        )

        col2.metric(
            "Columns",
            f"{cleaned_df.shape[1]:,}"
        )

        col3.metric(
            "ML Results",
            "Available" if ml_results else "Not available"
        )

        st.write("**Available columns:**")

        st.write(
            ", ".join(map(str, cleaned_df.columns))
        )

        st.write(
            "**Customer segmentation:**",
            "Available" if segmentation_results else "Not available"
        )

    # --------------------------------------------------
    # SUGGESTED QUESTIONS
    # --------------------------------------------------

    st.markdown("### What would you like to know?")

    suggestions = [
        "Give me an overview of this dataset.",
        "Show me the distribution of customers by city.",
        "Which columns have the highest correlation?",
        "What is the churn distribution?",
        "Show me the top 10 customers by monthly bill.",
        "Explain the customer segments."
    ]

    cols = st.columns(2)

    for index, question in enumerate(suggestions):

        with cols[index % 2]:

            if st.button(
                question,
                key=f"assistant_suggestion_{index}",
                use_container_width=True
            ):

                st.session_state["assistant_pending_question"] = question

    st.divider()

    # --------------------------------------------------
    # CHAT HISTORY
    # --------------------------------------------------

    st.markdown("### 💬 Conversation")

    conversation = assistant.conversation_history

    if not conversation:

        st.info(
            "Hello! I'm your Cognivis Business Assistant. "
            "Ask me anything about your uploaded dataset."
        )

    for message in conversation:

        role = message.get("role")

        if role not in ("user", "assistant"):
            continue

        with st.chat_message(role):

            st.markdown(message.get("content", ""))

    # --------------------------------------------------
    # USER QUESTION
    # --------------------------------------------------

    question = st.chat_input(
        "Ask a question about your business data..."
    )

    pending_question = st.session_state.pop(
        "assistant_pending_question",
        None
    )

    if pending_question:
        question = pending_question

    if question:

        with st.spinner(
            "Cognivis is analyzing your question..."
        ):

            try:

                response = assistant.ask(question)

                st.session_state["cognivis_last_result"] = response

            except Exception as error:

                st.session_state["cognivis_last_result"] = {
                    "status": "error",
                    "answer": "Something went wrong while processing your question.",
                    "error": str(error)
                }

        st.rerun()

    # --------------------------------------------------
    # LATEST ANALYSIS RESULT
    # --------------------------------------------------

    last_result = st.session_state.get(
        "cognivis_last_result"
    )

    if last_result:

        if last_result.get("status") == "error":

            st.error(
                last_result.get(
                    "answer",
                    "An error occurred."
                )
            )

            if last_result.get("error"):

                with st.expander("Technical details"):
                    st.code(last_result["error"])

        elif last_result.get("status") == "unsupported":

            st.warning(
                last_result.get(
                    "answer",
                    "This question is not currently supported."
                )
            )

        else:

            execution_result = last_result.get(
                "execution_result"
            )

            if execution_result:

                with st.expander(
                    "📈 View Python Analysis Results",
                    expanded=True
                ):

                    render_execution_result(
                        execution_result
                    )

            analytical_plan = last_result.get(
                "analytical_plan"
            )

            if analytical_plan:

                with st.expander(
                    "View analytical plan"
                ):

                    st.json(analytical_plan)

    # --------------------------------------------------
    # RESET CONVERSATION
    # --------------------------------------------------

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        type="secondary"
    ):

        assistant.reset_conversation()

        st.session_state["cognivis_last_result"] = None

        st.rerun()
