
import streamlit as st

from frontend.utils.session_state import initialize_session_state

# Dashboard
from frontend.components.dashboard import render_dashboard

# Data Management
from frontend.components.upload import render_upload_section
from frontend.components.data_overview import render_data_overview
from frontend.components.review import render_review_section
from frontend.components.analytics import render_analytics_section

# Machine Learning
from frontend.components.ml_training import render_ml_training
from frontend.components.customer_predictions import render_customer_predictions
from frontend.components.explainability import render_explainability
from frontend.components.recommendations import render_recommendations
from frontend.components.segmentation import render_segmentation

# AI Assistant
from frontend.components.ai_assistant import render_ai_assistant


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cognivis | Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. INITIALIZE SESSION STATE
# --------------------------------------------------

initialize_session_state()


# --------------------------------------------------
# 3. SHARED HELPERS
# --------------------------------------------------

def get_analysis_result():

    result = st.session_state.get("result")

    if result is None:
        return None

    if "industry_result" not in result:

        st.warning(
            "Your previous dataset analysis is outdated. "
            "Please analyze the dataset again."
        )

        return None

    return result


def require_approved_dataset():

    result = get_analysis_result()

    if result is None:

        st.info(
            "No analyzed dataset is available. "
            "Go to Data Preparation to upload and analyze a dataset."
        )

        return None

    if not st.session_state.get("approved", False):

        st.warning(
            "Please review and approve your dataset "
            "before accessing this functionality."
        )

        return None

    return result


# --------------------------------------------------
# 4. DASHBOARD
# --------------------------------------------------

def dashboard_page():

    render_dashboard()


# --------------------------------------------------
# 5. DATA PREPARATION
# --------------------------------------------------

def data_preparation_page():

    st.title("📁 Data Preparation")

    st.caption(
        "Upload, profile, clean and review your business dataset."
    )

    st.divider()

    render_upload_section()

    result = get_analysis_result()

    if result is not None:

        st.divider()

        render_data_overview(result)

        st.divider()

        render_review_section(result)


# --------------------------------------------------
# 6. ANALYTICS
# --------------------------------------------------

def analytics_page():

    st.title("📈 Business Analytics")

    st.caption(
        "Explore your dataset through statistics, "
        "visualizations and business insights."
    )

    st.divider()

    result = require_approved_dataset()

    if result is None:
        return

    render_analytics_section(result)


# --------------------------------------------------
# 7. MODEL TRAINING
# --------------------------------------------------

def model_training_page():

    result = require_approved_dataset()

    if result is None:
        return

    render_ml_training(
        result["cleaned_dataframe"]
    )


# --------------------------------------------------
# 8. CUSTOMER PREDICTIONS
# --------------------------------------------------

def customer_predictions_page():

    result = require_approved_dataset()

    if result is None:
        return

    render_customer_predictions()


# --------------------------------------------------
# 9. SHAP EXPLAINABILITY
# --------------------------------------------------

def explainability_page():

    result = require_approved_dataset()

    if result is None:
        return

    render_explainability(
        result["cleaned_dataframe"]
    )


# --------------------------------------------------
# 10. BUSINESS RECOMMENDATIONS
# --------------------------------------------------

def recommendations_page():

    result = require_approved_dataset()

    if result is None:
        return

    render_recommendations(
        result["cleaned_dataframe"]
    )


# --------------------------------------------------
# 11. CUSTOMER SEGMENTATION
# --------------------------------------------------

def segmentation_page():

    result = require_approved_dataset()

    if result is None:
        return

    render_segmentation(
        result["cleaned_dataframe"]
    )


# --------------------------------------------------
# 12. AI BUSINESS ASSISTANT
# --------------------------------------------------

def ai_assistant_page():

    result = require_approved_dataset()

    if result is None:
        return

    render_ai_assistant(
        cleaned_df=result["cleaned_dataframe"],
        ml_results=st.session_state.get("ml_results"),
        segmentation_results=st.session_state.get("segmentation_results")
    )


# --------------------------------------------------
# 13. SIDEBAR BRANDING
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🧠 COGNIVIS")

    st.caption(
        "From raw data to intelligent decisions"
    )

    st.divider()

    st.caption(
        "BUSINESS INTELLIGENCE PLATFORM"
    )


# --------------------------------------------------
# 14. MULTI-PAGE NAVIGATION
# --------------------------------------------------

pages = {

    "Overview": [

        st.Page(
            dashboard_page,
            title="Dashboard",
            icon=":material/dashboard:",
            default=True
        )

    ],

    "Data Management": [

        st.Page(
            data_preparation_page,
            title="Data Preparation",
            icon=":material/database:"
        ),

        st.Page(
            analytics_page,
            title="Analytics",
            icon=":material/monitoring:"
        )

    ],

    "Machine Learning": [

        st.Page(
            model_training_page,
            title="Model Training",
            icon=":material/model_training:"
        ),

        st.Page(
            customer_predictions_page,
            title="Customer Predictions",
            icon=":material/groups:"
        ),

        st.Page(
            explainability_page,
            title="SHAP Explainability",
            icon=":material/psychology:"
        ),

        st.Page(
            recommendations_page,
            title="Business Recommendations",
            icon=":material/lightbulb:"
        ),

        st.Page(
            segmentation_page,
            title="Customer Segmentation",
            icon=":material/group_work:"
        )

    ],

    "AI Tools": [

        st.Page(
            ai_assistant_page,
            title="AI Business Assistant",
            icon=":material/smart_toy:"
        )

    ]

}


# --------------------------------------------------
# 15. RUN APPLICATION
# --------------------------------------------------

navigation = st.navigation(pages)

navigation.run()
