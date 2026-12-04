
import streamlit as st
import pandas as pd
import plotly.express as px

from frontend.utils.api_client import analyze_dataset


def render_analytics_section(result):
    """Render business analytics using the FastAPI backend."""

    cleaned_df = result["cleaned_dataframe"]

    # --------------------------------------------------
    # 1. FETCH ANALYTICS FROM FASTAPI
    # --------------------------------------------------

    try:
        api_response = analyze_dataset()

        if api_response.get("status") != "success":
            st.error(
                "Unable to retrieve analytics from the backend."
            )
            return

        eda = api_response["analytics"]

    except Exception as error:
        st.error(f"Analytics API error: {error}")
        return

    industry_analytics = result["industry_analytics"]
    kpis = industry_analytics["kpis"]
    insights = result["business_insights"]

    # --------------------------------------------------
    # 2. PAGE HEADER
    # --------------------------------------------------

    st.title("Business Analytics")

    st.caption(
        "Explore business performance, discover patterns "
        "and understand your data through interactive analytics."
    )

    st.divider()

    # --------------------------------------------------
    # 3. INDUSTRY KPI OVERVIEW
    # --------------------------------------------------

    st.subheader("Business Performance Overview")

    if kpis:

        columns = st.columns(min(len(kpis), 4))

        for index, (name, value) in enumerate(kpis.items()):

            with columns[index % len(columns)]:

                st.metric(
                    label=name.replace("_", " ").title(),
                    value=value
                )

    else:

        st.info(
            "No industry-specific KPIs could be calculated "
            "from the available dataset."
        )

    for message in industry_analytics["messages"]:
        st.caption(message)

    # --------------------------------------------------
    # 4. ANALYTICS NAVIGATION
    # --------------------------------------------------

    st.divider()

    (
        overview_tab,
        numerical_tab,
        categorical_tab,
        insights_tab
    ) = st.tabs([
        "📊 Overview",
        "🔢 Numerical Analysis",
        "📋 Categorical Analysis",
        "💡 Insights & Correlations"
    ])

    # --------------------------------------------------
    # TAB 1: OVERVIEW
    # --------------------------------------------------

    with overview_tab:

        st.subheader("Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            f"{len(cleaned_df):,}"
        )

        col2.metric(
            "Total Columns",
            f"{len(cleaned_df.columns):,}"
        )

        col3.metric(
            "Numerical Features",
            len(eda["numeric_summary"])
        )

        col4.metric(
            "Categorical Features",
            len(eda["categorical_summary"])
        )

        st.divider()

        st.subheader("Dataset Preview")

        st.dataframe(
            cleaned_df.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Showing the first 10 records from the approved dataset."
        )

    # --------------------------------------------------
    # TAB 2: NUMERICAL ANALYSIS
    # --------------------------------------------------

    with numerical_tab:

        st.subheader("Numerical Feature Analysis")

        numeric_summary = eda["numeric_summary"]

        if numeric_summary:

            numeric_columns = list(numeric_summary.keys())

            selected_column = st.selectbox(
                "Select numerical feature",
                options=numeric_columns,
                key="analytics_numeric_column"
            )

            stats = numeric_summary[selected_column]

            st.markdown(
                f"### {selected_column.replace('_', ' ').title()}"
            )

            stat_columns = st.columns(4)

            stat_columns[0].metric(
                "Mean",
                f"{stats.get('mean', 0):,.2f}"
            )

            stat_columns[1].metric(
                "Median",
                f"{stats.get('median', 0):,.2f}"
            )

            stat_columns[2].metric(
                "Minimum",
                f"{stats.get('min', 0):,.2f}"
            )

            stat_columns[3].metric(
                "Maximum",
                f"{stats.get('max', 0):,.2f}"
            )

            st.divider()

            col1, col2 = st.columns(2)

            with col1:

                fig = px.histogram(
                    cleaned_df,
                    x=selected_column,
                    nbins=30,
                    title="Feature Distribution",
                    marginal="box"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:

                fig = px.box(
                    cleaned_df,
                    y=selected_column,
                    title="Outlier Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with st.expander("View Complete Statistical Summary"):

                st.json(stats)

        else:

            st.info(
                "No numerical columns were found in this dataset."
            )

    # --------------------------------------------------
    # TAB 3: CATEGORICAL ANALYSIS
    # --------------------------------------------------

    with categorical_tab:

        st.subheader("Categorical Feature Analysis")

        categorical_summary = eda["categorical_summary"]

        if categorical_summary:

            categorical_columns = list(
                categorical_summary.keys()
            )

            selected_column = st.selectbox(
                "Select categorical feature",
                options=categorical_columns,
                key="analytics_categorical_column"
            )

            stats = categorical_summary[selected_column]

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Unique Categories",
                    stats["unique_values"]
                )

            with col2:

                st.metric(
                    "Most Common Category",
                    str(stats["most_common"])
                )

            st.divider()

            value_counts = stats["value_counts"]

            category_df = pd.DataFrame({
                selected_column: list(value_counts.keys()),
                "Count": list(value_counts.values())
            })

            category_df = category_df.sort_values(
                by="Count",
                ascending=False
            )

            col1, col2 = st.columns(2)

            with col1:

                fig = px.bar(
                    category_df,
                    x=selected_column,
                    y="Count",
                    title="Category Distribution",
                    text="Count"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:

                fig = px.pie(
                    category_df,
                    names=selected_column,
                    values="Count",
                    title="Category Proportion",
                    hole=0.4
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Category Frequency Table")

            st.dataframe(
                category_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No categorical columns were found in this dataset."
            )

    # --------------------------------------------------
    # TAB 4: INSIGHTS AND CORRELATIONS
    # --------------------------------------------------

    with insights_tab:

        st.subheader("Feature Correlation Analysis")

        correlations = eda["correlations"]

        if correlations:

            correlation_df = pd.DataFrame(correlations)

            fig = px.imshow(
                correlation_df,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Heatmap"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Correlation ranges from -1 to +1. "
                "Correlation does not necessarily imply causation."
            )

        else:

            st.info(
                "Not enough numerical features are available "
                "for correlation analysis."
            )

        st.divider()

        st.subheader("Automatic Business Insights")

        if insights:

            for index, insight in enumerate(insights, start=1):

                with st.container(border=True):

                    col1, col2 = st.columns([3, 1])

                    with col1:

                        st.markdown(
                            f"**{index}. {insight['column']}**"
                        )

                        st.write(
                            insight["message"]
                        )

                    with col2:

                        st.caption("Insight Category")

                        st.markdown(
                            f"**{insight['type'].title()}**"
                        )

        else:

            st.info(
                "No significant patterns were detected "
                "in the available dataset."
            )

    # --------------------------------------------------
    # 5. FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "COGNIVIS | Business Analytics Workspace"
    )
