
import streamlit as st
import pandas as pd
import plotly.express as px


def render_customer_predictions():
    """Render the Cognivis Customer Intelligence Workspace."""

    # --------------------------------------------------
    # 1. PAGE HEADER
    # --------------------------------------------------

    st.title("👥 Customer Intelligence")

    st.caption(
        "Identify customers at risk, explore churn probabilities "
        "and prioritize business retention efforts."
    )

    st.divider()

    # --------------------------------------------------
    # 2. CHECK TRAINED MODELS
    # --------------------------------------------------

    ml_results = st.session_state.get("ml_results")

    if ml_results is None:

        st.warning(
            "No trained models found. "
            "Please train models in Model Training first."
        )

        return

    available_models = list(ml_results["models"].keys())

    if not available_models:
        st.warning("No trained model results are available.")
        return

    # --------------------------------------------------
    # 3. MODEL SELECTION
    # --------------------------------------------------

    st.subheader("Prediction Configuration")

    selected_model = st.selectbox(
        "Select prediction model",
        options=available_models,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
        key="prediction_model"
    )

    model_result = ml_results["models"][selected_model]

    customer_df = model_result[
        "customer_predictions"
    ].copy()

    if customer_df.empty:
        st.info("No customer predictions are available.")
        return

    required_columns = {
        "risk_category",
        "churn_probability"
    }

    missing_columns = required_columns - set(customer_df.columns)

    if missing_columns:
        st.error(
            f"Prediction results are missing columns: "
            f"{', '.join(missing_columns)}"
        )
        return

    st.caption(
        "Predictions are generated using the final model "
        "refitted on the complete approved dataset. "
        "These are in-sample predictions, not independent "
        "test-set predictions."
    )

    # --------------------------------------------------
    # 4. RISK SUMMARY
    # --------------------------------------------------

    st.divider()

    st.subheader("Customer Risk Overview")

    risk_order = ["High", "Medium", "Low"]

    risk_counts = (
        customer_df["risk_category"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
    )

    total_customers = len(customer_df)

    high_risk = int(risk_counts["High"])
    medium_risk = int(risk_counts["Medium"])
    low_risk = int(risk_counts["Low"])

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "High Risk",
        f"{high_risk:,}",
        help="Customers with predicted churn probability of 70% or higher."
    )

    col3.metric(
        "Medium Risk",
        f"{medium_risk:,}",
        help="Customers with predicted churn probability between 40% and 70%."
    )

    col4.metric(
        "Low Risk",
        f"{low_risk:,}",
        help="Customers with predicted churn probability below 40%."
    )

    # --------------------------------------------------
    # 5. RISK DISTRIBUTION
    # --------------------------------------------------

    st.divider()

    st.subheader("Risk Distribution")

    risk_chart_df = pd.DataFrame({
        "Risk Category": risk_order,
        "Customers": [
            high_risk,
            medium_risk,
            low_risk
        ]
    })

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            risk_chart_df,
            names="Risk Category",
            values="Customers",
            hole=0.55,
            color="Risk Category",
            color_discrete_map={
                "High": "#EF4444",
                "Medium": "#F59E0B",
                "Low": "#22C55E"
            },
            title="Customer Risk Distribution"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            risk_chart_df,
            x="Risk Category",
            y="Customers",
            color="Risk Category",
            color_discrete_map={
                "High": "#EF4444",
                "Medium": "#F59E0B",
                "Low": "#22C55E"
            },
            text="Customers",
            title="Customers by Risk Category"
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Risk Category",
            yaxis_title="Number of Customers"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------------
    # 6. CUSTOMER FILTERS
    # --------------------------------------------------

    st.divider()

    st.subheader("Customer Explorer")

    col1, col2 = st.columns([2, 1])

    with col1:

        search_query = st.text_input(
            "Search customers",
            placeholder="Search by customer ID or name...",
            key="customer_search"
        )

    with col2:

        risk_filter = st.multiselect(
            "Risk category",
            options=risk_order,
            default=risk_order,
            key="customer_risk_filter"
        )

    filtered_df = customer_df[
        customer_df["risk_category"].isin(risk_filter)
    ].copy()

    # Search customer ID and name where available
    searchable_columns = [
        column
        for column in ["customer_id", "customer_name"]
        if column in filtered_df.columns
    ]

    if search_query and searchable_columns:

        search_mask = pd.Series(
            False,
            index=filtered_df.index
        )

        for column in searchable_columns:

            search_mask |= (
                filtered_df[column]
                .astype(str)
                .str.contains(
                    search_query,
                    case=False,
                    na=False
                )
            )

        filtered_df = filtered_df[search_mask]

    elif search_query and not searchable_columns:

        st.caption(
            "This dataset has no customer ID or name column "
            "for text-based search."
        )

    # --------------------------------------------------
    # 7. SORTING
    # --------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        sort_order = st.selectbox(
            "Sort customers",
            options=[
                "Highest churn probability",
                "Lowest churn probability",
                "Customer ID"
            ],
            key="customer_sort_order"
        )

    with col2:

        st.metric(
            "Matching Customers",
            f"{len(filtered_df):,}"
        )

    if sort_order == "Highest churn probability":

        filtered_df = filtered_df.sort_values(
            "churn_probability",
            ascending=False
        )

    elif sort_order == "Lowest churn probability":

        filtered_df = filtered_df.sort_values(
            "churn_probability",
            ascending=True
        )

    elif sort_order == "Customer ID":

        if "customer_id" in filtered_df.columns:

            filtered_df = filtered_df.sort_values(
                "customer_id"
            )

    # --------------------------------------------------
    # 8. CUSTOMER PREDICTION TABLE
    # --------------------------------------------------

    st.divider()

    st.subheader("Customer Predictions")

    display_df = filtered_df.copy()

    display_df["churn_probability"] = (
        display_df["churn_probability"] * 100
    ).round(2)

    display_df = display_df.rename(
        columns={
            "churn_probability": "Churn Probability (%)",
            "risk_category": "Risk Category"
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # 9. INDIVIDUAL CUSTOMER PROFILE
    # --------------------------------------------------

    st.divider()

    st.subheader("Individual Customer Profile")

    if not filtered_df.empty:

        customer_indices = filtered_df.index.tolist()

        selected_customer_index = st.selectbox(
            "Select customer to inspect",
            options=customer_indices,
            format_func=lambda index: (
                str(customer_df.loc[index, "customer_id"])
                if "customer_id" in customer_df.columns
                else f"Dataset Row {index}"
            ),
            key="individual_customer_profile"
        )

        selected_customer = customer_df.loc[
            selected_customer_index
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Risk Category",
            selected_customer["risk_category"]
        )

        col2.metric(
            "Churn Probability",
            f"{selected_customer['churn_probability']:.2%}"
        )

        col3.metric(
            "Predicted Class",
            str(selected_customer.get("predicted_churn", "Not available"))
        )

        with st.expander(
            "View Complete Customer Information",
            expanded=True
        ):

            customer_details = (
                selected_customer
                .drop(labels=["churn_probability"], errors="ignore")
                .to_frame(name="Value")
            )

            st.dataframe(
                customer_details,
                use_container_width=True
            )

    else:

        st.info(
            "No customers match the selected search and risk filters."
        )

    # --------------------------------------------------
    # 10. DOWNLOAD PREDICTIONS
    # --------------------------------------------------

    st.divider()

    st.subheader("Export Predictions")

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered Customer Predictions",
        data=csv_data,
        file_name="cognivis_customer_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )

    # --------------------------------------------------
    # 11. FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "COGNIVIS | Customer Intelligence Workspace"
    )
