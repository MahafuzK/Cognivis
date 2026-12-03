
import streamlit as st
import pandas as pd


def render_dashboard():
    """Render the Cognivis business intelligence dashboard."""

    # --------------------------------------------------
    # 1. HEADER
    # --------------------------------------------------

    st.markdown(
        """
        <div style="padding: 10px 0 20px 0;">
            <h1 style="font-size: 36px; margin-bottom: 5px;">
                Welcome to Cognivis 👋
            </h1>
            <p style="font-size: 16px; color: #9CA3AF;">
                From raw data to intelligent decisions.
                Your business intelligence workspace.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # --------------------------------------------------
    # 2. DATASET INFORMATION
    # --------------------------------------------------

    result = st.session_state.get("result")

    if result is None:

        st.info(
            "No dataset available yet. Upload your business "
            "dataset to get started with Cognivis."
        )

        st.markdown("### Getting Started")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 📁 Upload Data")
            st.caption(
                "Import your business data in CSV or Excel format."
            )

        with col2:
            st.markdown("#### 📊 Explore Analytics")
            st.caption(
                "Discover patterns, correlations and business insights."
            )

        with col3:
            st.markdown("#### 🤖 Build Intelligence")
            st.caption(
                "Train ML models and generate customer predictions."
            )

        return

    if "industry_result" not in result:

        st.warning(
            "Your previous dataset analysis is outdated. "
            "Please analyze the dataset again."
        )

        return

    cleaned_df = result["cleaned_dataframe"]

    # --------------------------------------------------
    # 3. DATASET STATUS
    # --------------------------------------------------

    approved = st.session_state.get("approved", False)

    industry_result = result.get("industry_result", {})

    industry = (
        industry_result.get("industry", "Unknown")
        if isinstance(industry_result, dict)
        else "Unknown"
    )

    st.subheader("Business Overview")

    if approved:
        st.success("Dataset approved and ready for analysis.")
    else:
        st.warning(
            "Dataset pending review. Approve it in Data Preparation "
            "to unlock Analytics and ML Studio."
        )

    # --------------------------------------------------
    # 4. KPI CARDS
    # --------------------------------------------------

    total_records = len(cleaned_df)
    total_columns = len(cleaned_df.columns)

    missing_values = int(
        cleaned_df.isnull().sum().sum()
    )

    duplicate_records = int(
        cleaned_df.duplicated().sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Records",
            value=f"{total_records:,}",
            help="Number of records in the cleaned dataset."
        )

    with col2:
        st.metric(
            label="Total Features",
            value=f"{total_columns:,}",
            help="Number of columns in the cleaned dataset."
        )

    with col3:
        st.metric(
            label="Missing Values",
            value=f"{missing_values:,}",
            help="Missing values remaining after cleaning."
        )

    with col4:
        st.metric(
            label="Duplicate Records",
            value=f"{duplicate_records:,}",
            help="Duplicate rows remaining in the cleaned dataset."
        )

    # --------------------------------------------------
    # 5. DATASET DETAILS
    # --------------------------------------------------

    st.divider()

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 🗂️ Dataset Profile")

        st.write(f"**Industry:** {industry}")

        st.write(f"**Records:** {total_records:,}")

        st.write(f"**Columns:** {total_columns:,}")

        st.write(
            f"**Approval Status:** "
            f"{'Approved' if approved else 'Pending Review'}"
        )

    with col2:

        st.markdown("#### 📋 Data Composition")

        numeric_count = len(
            cleaned_df.select_dtypes(include="number").columns
        )

        categorical_count = len(
            cleaned_df.select_dtypes(
                include=["object", "category", "bool"]
            ).columns
        )

        date_count = len(
            cleaned_df.select_dtypes(
                include=["datetime", "datetimetz"]
            ).columns
        )

        st.write(f"**Numeric Columns:** {numeric_count}")

        st.write(f"**Categorical Columns:** {categorical_count}")

        st.write(f"**Date Columns:** {date_count}")

    # --------------------------------------------------
    # 6. DATASET PREVIEW
    # --------------------------------------------------

    st.divider()

    st.subheader("Dataset Preview")

    st.caption(
        "A quick look at the cleaned business dataset."
    )

    st.dataframe(
        cleaned_df.head(5),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # 7. WORKSPACE OVERVIEW
    # --------------------------------------------------

    st.divider()

    st.subheader("Your Cognivis Workspace")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 📁 Data Management")

            st.write(
                "Prepare your dataset, review data quality "
                "and explore business analytics."
            )

            st.caption(
                "Data Preparation · Analytics"
            )

    with col2:

        with st.container(border=True):

            st.markdown("### 🤖 Machine Learning")

            st.write(
                "Train classification models, predict customer "
                "risk and generate business recommendations."
            )

            st.caption(
                "Model Training · Predictions · SHAP · Recommendations"
            )

    # --------------------------------------------------
    # 8. FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "COGNIVIS | Intelligent Business Data Platform"
    )
