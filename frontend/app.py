
import streamlit as st

from frontend.utils.session_state import initialize_session_state
from frontend.components.upload import render_upload_section
from frontend.components.data_overview import render_data_overview
from frontend.components.review import render_review_section
from frontend.components.analytics import render_analytics_section
from frontend.components.ml_workspace import render_ml_workspace


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cognivis",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# 2. INITIALIZE SESSION STATE
# --------------------------------------------------

initialize_session_state()


# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.title("📊 Cognivis")
st.subheader("Intelligent Business Data Platform")

st.write(
    "Upload your business dataset to discover patterns, "
    "understand your data and generate business insights."
)


# --------------------------------------------------
# 4. DATASET UPLOAD
# --------------------------------------------------

render_upload_section()


# --------------------------------------------------
# 5. DISPLAY DATASET RESULTS
# --------------------------------------------------

result = st.session_state.get("result")

if result is not None:

    if "industry_result" not in result:

        st.warning(
            "Your previous analysis is outdated. "
            "Please analyze the dataset again."
        )

    else:

        # Dataset overview
        render_data_overview(result)

        # Dataset approval and feedback
        render_review_section(result)

        # Business analytics and ML
        if st.session_state["approved"]:

            render_analytics_section(result)

            render_ml_workspace(
                result["cleaned_dataframe"]
            )
