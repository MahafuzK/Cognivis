
import streamlit as st
import pandas as pd
import plotly.express as px
import requests

from frontend.utils.api_client import generate_explanation
from src.recommendations.engine import generate_recommendations


def render_explainability(cleaned_df):
    """Render the Cognivis Explainable AI workspace."""

    # --------------------------------------------------
    # 1. PAGE HEADER
    # --------------------------------------------------

    st.title("🧠 Explainable AI")

    st.caption(
        "Understand model decisions, investigate customer-level "
        "churn drivers and discover actionable business strategies."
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

    available_models = list(
        ml_results.get("models", {}).keys()
    )

    if not available_models:
        st.warning("No trained models are available.")
        return

    # --------------------------------------------------
    # 3. MODEL AND CUSTOMER SELECTION
    # --------------------------------------------------

    st.subheader("Explanation Configuration")

    selected_model = st.selectbox(
        "Select machine learning model",
        options=available_models,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
        key="explainability_model"
    )

    model_result = ml_results["models"][selected_model]

    # API returns customer predictions as a list of dictionaries.
    prediction_data = model_result.get(
        "customer_predictions",
        model_result.get("predictions", [])
    )

    customer_df = pd.DataFrame(prediction_data)

    if customer_df.empty:
        st.warning("No customer predictions are available.")
        return

    customer_df = customer_df.reset_index(drop=True)

    customer_indices = customer_df.index.tolist()

    col1, col2 = st.columns(2)

    with col1:

        selected_customer_index = st.selectbox(
            "Select customer",
            options=customer_indices,
            format_func=lambda index: (
                str(customer_df.loc[index, "customer_id"])
                if "customer_id" in customer_df.columns
                else f"Dataset Row {index}"
            ),
            key="explainability_customer"
        )

    with col2:

        st.metric(
            "Selected Model",
            selected_model.replace("_", " ").title()
        )

    # --------------------------------------------------
    # 4. CUSTOMER PREDICTION SUMMARY
    # --------------------------------------------------

    customer = customer_df.loc[selected_customer_index]

    st.divider()

    st.subheader("Customer Prediction Overview")

    col1, col2, col3 = st.columns(3)

    probability = customer.get("churn_probability", 0)

    col1.metric(
        "Churn Probability",
        f"{float(probability):.2%}"
    )

    col2.metric(
        "Risk Category",
        str(customer.get("risk_category", "Not available"))
    )

    predicted_class = customer.get(
        "predicted_churn",
        customer.get("predicted_status", "Not available")
    )

    col3.metric(
        "Predicted Class",
        str(predicted_class)
    )

    st.caption(
        "The probability represents the selected model's estimated "
        "churn probability, not a guarantee of customer behavior."
    )

    # --------------------------------------------------
    # 5. GENERATE SHAP EXPLANATION THROUGH FASTAPI
    # --------------------------------------------------

    st.divider()

    st.subheader("Generate Explanation")

    if st.button(
        "🔍 Generate SHAP Explanation",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Calculating global and customer-level SHAP values..."
            ):

                api_response = generate_explanation(
                    model_name=selected_model,
                    customer_index=selected_customer_index
                )

                shap_results = api_response["results"]

                st.session_state["shap_results"] = {
                    "model_name": selected_model,
                    "customer_index": selected_customer_index,
                    "results": shap_results
                }

                st.success(
                    "SHAP explanation generated successfully!"
                )

        except requests.exceptions.RequestException as error:

            st.error(
                f"Explainability API request failed: {error}"
            )

        except Exception as error:

            st.error(
                f"Unable to generate SHAP explanation: {error}"
            )

    # --------------------------------------------------
    # 6. LOAD SAVED EXPLANATION
    # --------------------------------------------------

    saved_shap = st.session_state.get("shap_results")

    if (
        saved_shap is None
        or saved_shap["model_name"] != selected_model
        or saved_shap["customer_index"] != selected_customer_index
    ):

        st.info(
            "Generate a SHAP explanation to explore "
            "the model's decision-making process."
        )

        return

    shap_results = saved_shap["results"]

    global_df = pd.DataFrame(
        shap_results.get("global_importance", [])
    )

    individual_df = pd.DataFrame(
        shap_results.get("individual_explanation", [])
    )

    if global_df.empty:
        st.warning("No global SHAP explanation is available.")
        return

    if individual_df.empty:
        st.warning("No individual SHAP explanation is available.")
        return

    # --------------------------------------------------
    # 7. EXPLANATION WORKSPACE TABS
    # --------------------------------------------------

    global_tab, individual_tab, recommendations_tab = st.tabs([
        "🌍 Global Explainability",
        "👤 Customer Explanation",
        "💡 Business Recommendations"
    ])

    # --------------------------------------------------
    # TAB 1: GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------

    with global_tab:

        st.subheader("Global Feature Importance")

        st.caption(
            "Features are ranked by their average absolute "
            "SHAP contribution across the analyzed dataset."
        )

        global_display = global_df.sort_values(
            "Importance",
            ascending=False
        ).copy()

        fig = px.bar(
            global_display,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Most Influential Features",
            color="Importance",
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            xaxis_title="Mean Absolute SHAP Value",
            yaxis_title="Feature"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Feature Importance Table")

        st.dataframe(
            global_display,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Global importance measures how strongly a feature "
            "influences predictions on average. It does not indicate "
            "whether that feature increases or decreases churn."
        )

    # --------------------------------------------------
    # TAB 2: INDIVIDUAL CUSTOMER EXPLANATION
    # --------------------------------------------------

    with individual_tab:

        st.subheader("Individual Customer Explanation")

        st.caption(
            "Understand which features pushed this customer's "
            "predicted churn probability higher or lower."
        )

        positive_df = individual_df[
            individual_df["SHAP Value"] > 0
        ].copy()

        negative_df = individual_df[
            individual_df["SHAP Value"] < 0
        ].copy()

        col1, col2 = st.columns(2)

        col1.metric(
            "Risk-Increasing Features",
            len(positive_df)
        )

        col2.metric(
            "Risk-Decreasing Features",
            len(negative_df)
        )

        st.divider()

        st.subheader("SHAP Feature Contributions")

        contribution_df = individual_df.sort_values(
            "SHAP Value",
            ascending=True
        ).copy()

        contribution_df["Impact Group"] = (
            contribution_df["SHAP Value"].apply(
                lambda value: (
                    "Increases Risk"
                    if value > 0
                    else "Decreases Risk"
                    if value < 0
                    else "No Impact"
                )
            )
        )

        fig = px.bar(
            contribution_df,
            x="SHAP Value",
            y="Feature",
            orientation="h",
            color="Impact Group",
            color_discrete_map={
                "Increases Risk": "#EF4444",
                "Decreases Risk": "#22C55E",
                "No Impact": "#94A3B8"
            },
            title="Factors Influencing This Customer's Prediction"
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Positive SHAP values push the model's predicted "
            "churn probability higher; negative values push it lower."
        )

        st.subheader("Feature-Level Explanation")

        display_columns = [
            "Feature",
            "Feature Value",
            "SHAP Value",
            "Impact"
        ]

        st.dataframe(
            individual_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**🔴 Factors Increasing Risk**")

            if not positive_df.empty:

                for _, row in positive_df.head(5).iterrows():

                    st.write(
                        f"• {row['Feature']}: "
                        f"+{row['SHAP Value']:.4f}"
                    )

            else:

                st.info("No positive SHAP contributions.")

        with col2:

            st.markdown("**🟢 Factors Decreasing Risk**")

            if not negative_df.empty:

                for _, row in negative_df.head(5).iterrows():

                    st.write(
                        f"• {row['Feature']}: "
                        f"{row['SHAP Value']:.4f}"
                    )

            else:

                st.info("No negative SHAP contributions.")

    # --------------------------------------------------
    # TAB 3: BUSINESS RECOMMENDATIONS
    # --------------------------------------------------

    with recommendations_tab:

        st.subheader("Actionable Business Recommendations")

        st.caption(
            "Suggested business actions based on features "
            "contributing positively to the selected customer's "
            "predicted churn probability."
        )

        if selected_customer_index >= len(cleaned_df):

            st.warning(
                "The selected customer is not available in the "
                "current cleaned dataset."
            )

        else:

            customer_data = cleaned_df.iloc[
                selected_customer_index
            ]

            risk_category = customer["risk_category"]

            recommendations = generate_recommendations(
                customer_data=customer_data,
                individual_explanation=individual_df,
                risk_category=risk_category
            )

            if recommendations:

                st.write(
                    f"{len(recommendations)} potential actions identified."
                )

                for index, recommendation in enumerate(
                    recommendations,
                    start=1
                ):

                    with st.container(border=True):

                        st.markdown(
                            f"**{index}. {recommendation['category']}**"
                        )

                        priority = recommendation["priority"]

                        if priority == "High":

                            st.error("High Priority")

                        elif priority == "Medium":

                            st.warning("Medium Priority")

                        else:

                            st.info("Low Priority")

                        st.write(
                            recommendation["recommendation"]
                        )

                        st.caption(
                            f"Triggering feature: "
                            f"{recommendation['triggering_feature']}"
                        )

                        st.caption(
                            f"Feature value: "
                            f"{recommendation['feature_value']} | "
                            f"SHAP value: "
                            f"{recommendation['shap_value']:.4f}"
                        )

            else:

                st.info(
                    "No matching business recommendations were generated "
                    "from the currently supported recommendation rules."
                )

        st.caption(
            "Recommendations are rule-based suggestions informed by "
            "SHAP contributions. They are not guaranteed interventions "
            "or proof of the cause of churn."
        )

    # --------------------------------------------------
    # 8. FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "COGNIVIS | Explainable AI Workspace"
    )
