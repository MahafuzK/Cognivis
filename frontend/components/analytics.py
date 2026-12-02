
import streamlit as st
import pandas as pd
import plotly.express as px


def render_analytics_section(result):
    """Render business analytics for the approved dataset."""

    cleaned_df = result["cleaned_dataframe"]
    eda = result["eda_results"]

    st.divider()
    st.header("Business Analytics")

    st.caption(
        "The following analysis is generated using "
        "your approved cleaned dataset."
    )

    # --------------------------------------------------
    # 1. INDUSTRY-SPECIFIC BUSINESS KPIs
    # --------------------------------------------------

    st.subheader("Industry-Specific Business KPIs")

    industry_analytics = result["industry_analytics"]
    kpis = industry_analytics["kpis"]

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
            "No industry-specific KPIs could be "
            "calculated from the available columns."
        )

    for message in industry_analytics["messages"]:
        st.caption(message)

    # --------------------------------------------------
    # 2. NUMERICAL ANALYSIS
    # --------------------------------------------------

    st.divider()
    st.subheader("Numerical Analysis")

    if eda["numeric_summary"]:

        for column, stats in eda["numeric_summary"].items():

            with st.expander(f"Analysis: {column}"):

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
    # 3. CATEGORICAL ANALYSIS
    # --------------------------------------------------

    st.subheader("Categorical Analysis")

    if eda["categorical_summary"]:

        for column, stats in eda["categorical_summary"].items():

            with st.expander(f"Analysis: {column}"):

                st.write(
                    "Most common:",
                    stats["most_common"]
                )

                st.write(
                    "Unique values:",
                    stats["unique_values"]
                )

                fig = px.bar(
                    x=list(stats["value_counts"].keys()),
                    y=list(stats["value_counts"].values()),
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

        st.info("No categorical columns found.")

    # --------------------------------------------------
    # 4. CORRELATION ANALYSIS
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
    # 5. AUTOMATIC BUSINESS INSIGHTS
    # --------------------------------------------------

    st.divider()
    st.header("Automatic Business Insights")

    insights = result["business_insights"]

    if insights:

        for insight in insights:

            with st.container(border=True):

                st.caption(
                    f"Category: {insight['type'].title()}"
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
