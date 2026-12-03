
import streamlit as st
import pandas as pd

from src.ml.explainer import generate_shap_explanations
from src.recommendations.engine import generate_recommendations


def render_recommendations(cleaned_df):
    """Render the Cognivis Business Action Center."""

    # --------------------------------------------------
    # 1. PAGE HEADER
    # --------------------------------------------------

    st.title("💡 Business Action Center")

    st.caption(
        "Turn customer risk predictions into evidence-based "
        "business actions and retention strategies."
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
        st.warning("No trained models are available.")
        return

    # --------------------------------------------------
    # 3. MODEL SELECTION
    # --------------------------------------------------

    st.subheader("Recommendation Configuration")

    selected_model = st.selectbox(
        "Select machine learning model",
        options=available_models,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
        key="recommendation_model"
    )

    model_result = ml_results["models"][selected_model]

    customer_df = model_result["customer_predictions"]

    if customer_df.empty:
        st.info("No customer predictions are available.")
        return

    # --------------------------------------------------
    # 4. CUSTOMER SELECTION
    # --------------------------------------------------

    customer_indices = customer_df.index.tolist()

    selected_customer_index = st.selectbox(
        "Select customer",
        options=customer_indices,
        format_func=lambda index: (
            str(customer_df.loc[index, "customer_id"])
            if "customer_id" in customer_df.columns
            else f"Dataset Row {index}"
        ),
        key="recommendation_customer"
    )

    customer = customer_df.loc[selected_customer_index]

    risk_category = customer["risk_category"]

    churn_probability = customer.get(
        "churn_probability",
        None
    )

    # --------------------------------------------------
    # 5. CUSTOMER RISK PROFILE
    # --------------------------------------------------

    st.divider()

    st.subheader("Customer Risk Profile")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Risk Category",
        risk_category
    )

    if churn_probability is not None:

        col2.metric(
            "Churn Probability",
            f"{churn_probability:.2%}"
        )

    col3.metric(
        "Customer ID",
        str(
            customer.get(
                "customer_id",
                selected_customer_index
            )
        )
    )

    st.caption(
        "Churn probability is a model estimate, not a guarantee "
        "of future customer behavior."
    )

    # --------------------------------------------------
    # 6. GENERATE RECOMMENDATIONS
    # --------------------------------------------------

    st.divider()

    st.subheader("Generate Business Actions")

    if st.button(
        "✨ Generate Recommendations",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Analyzing customer risk factors and SHAP explanations..."
            ):

                X = cleaned_df[
                    ml_results["features"]
                ].copy()

                shap_results = generate_shap_explanations(
                    model=model_result["final_model"],
                    X=X,
                    customer_index=selected_customer_index
                )

                individual_df = shap_results[
                    "individual_explanation"
                ]

                customer_data = cleaned_df.loc[
                    selected_customer_index
                ]

                recommendations = generate_recommendations(
                    customer_data=customer_data,
                    individual_explanation=individual_df,
                    risk_category=risk_category
                )

                st.session_state["business_recommendations"] = {
                    "model_name": selected_model,
                    "customer_index": selected_customer_index,
                    "recommendations": recommendations
                }

                st.success(
                    "Business recommendation analysis completed!"
                )

        except Exception as error:

            st.error(
                f"Unable to generate recommendations: {error}"
            )

    # --------------------------------------------------
    # 7. LOAD SAVED RECOMMENDATIONS
    # --------------------------------------------------

    saved_results = st.session_state.get(
        "business_recommendations"
    )

    if (
        saved_results is None
        or saved_results["model_name"] != selected_model
        or saved_results["customer_index"] != selected_customer_index
    ):

        st.info(
            "Generate recommendations to see suggested business actions."
        )

        return

    recommendations = saved_results["recommendations"]

    # --------------------------------------------------
    # 8. RECOMMENDATION SUMMARY
    # --------------------------------------------------

    st.divider()

    st.header("Recommendation Overview")

    high_count = sum(
        item["priority"] == "High"
        for item in recommendations
    )

    medium_count = sum(
        item["priority"] == "Medium"
        for item in recommendations
    )

    low_count = sum(
        item["priority"] == "Low"
        for item in recommendations
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Actions",
        len(recommendations)
    )

    col2.metric(
        "High Priority",
        high_count
    )

    col3.metric(
        "Medium Priority",
        medium_count
    )

    col4.metric(
        "Low Priority",
        low_count
    )

    # --------------------------------------------------
    # 9. DISPLAY RECOMMENDATION CARDS
    # --------------------------------------------------

    st.divider()

    st.header("Recommended Business Actions")

    if recommendations:

        st.caption(
            "Actions are generated by matching features that increase "
            "predicted churn risk with the current business rules."
        )

        priority_order = {
            "High": 0,
            "Medium": 1,
            "Low": 2
        }

        sorted_recommendations = sorted(
            recommendations,
            key=lambda item: priority_order.get(
                item["priority"], 3
            )
        )

        for index, recommendation in enumerate(
            sorted_recommendations,
            start=1
        ):

            with st.container(border=True):

                col1, col2 = st.columns([3, 1])

                with col1:

                    st.markdown(
                        f"### {index}. {recommendation['category']}"
                    )

                with col2:

                    priority = recommendation["priority"]

                    if priority == "High":
                        st.error("HIGH PRIORITY")

                    elif priority == "Medium":
                        st.warning("MEDIUM PRIORITY")

                    else:
                        st.info("LOW PRIORITY")

                st.write(
                    recommendation["recommendation"]
                )

                st.divider()

                st.markdown("**Why was this recommended?**")

                col1, col2 = st.columns(2)

                col1.write(
                    f"**Triggering Feature:** "
                    f"{recommendation['triggering_feature']}"
                )

                col2.write(
                    f"**Original Feature Value:** "
                    f"{recommendation['feature_value']}"
                )

                st.caption(
                    f"SHAP contribution: "
                    f"{recommendation['shap_value']:.4f}"
                )

    else:

        st.info(
            "No matching recommendations were identified "
            "using the current business rules and SHAP explanation."
        )

    # --------------------------------------------------
    # 10. EXPORT RECOMMENDATIONS
    # --------------------------------------------------

    if recommendations:

        st.divider()

        st.subheader("Export Recommendation Report")

        export_df = pd.DataFrame(
            sorted_recommendations
        )

        export_df.insert(
            0,
            "Customer ID",
            customer.get(
                "customer_id",
                selected_customer_index
            )
        )

        export_df.insert(
            1,
            "Risk Category",
            risk_category
        )

        export_df.insert(
            2,
            "Churn Probability",
            churn_probability
        )

        csv_data = export_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Recommendation Report",
            data=csv_data,
            file_name="cognivis_business_recommendations.csv",
            mime="text/csv",
            use_container_width=True
        )

    # --------------------------------------------------
    # 11. FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "COGNIVIS | Business Action Center"
    )

import streamlit as st
import pandas as pd

from src.ml.explainer import generate_shap_explanations
from src.recommendations.engine import generate_recommendations


def render_recommendations(cleaned_df):
    """Render the Cognivis Business Action Center."""

    # --------------------------------------------------
    # 1. PAGE HEADER
    # --------------------------------------------------

    st.title("💡 Business Action Center")

    st.caption(
        "Turn customer risk predictions into evidence-based "
        "business actions and retention strategies."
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
        st.warning("No trained models are available.")
        return

    # --------------------------------------------------
    # 3. MODEL SELECTION
    # --------------------------------------------------

    st.subheader("Recommendation Configuration")

    selected_model = st.selectbox(
        "Select machine learning model",
        options=available_models,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
        key="recommendation_model"
    )

    model_result = ml_results["models"][selected_model]

    customer_df = model_result["customer_predictions"]

    if customer_df.empty:
        st.info("No customer predictions are available.")
        return

    # --------------------------------------------------
    # 4. CUSTOMER SELECTION
    # --------------------------------------------------

    customer_indices = customer_df.index.tolist()

    selected_customer_index = st.selectbox(
        "Select customer",
        options=customer_indices,
        format_func=lambda index: (
            str(customer_df.loc[index, "customer_id"])
            if "customer_id" in customer_df.columns
            else f"Dataset Row {index}"
        ),
        key="recommendation_customer"
    )

    customer = customer_df.loc[selected_customer_index]

    risk_category = customer["risk_category"]

    churn_probability = customer.get(
        "churn_probability",
        None
    )

    # --------------------------------------------------
    # 5. CUSTOMER RISK PROFILE
    # --------------------------------------------------

    st.divider()

    st.subheader("Customer Risk Profile")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Risk Category",
        risk_category
    )

    if churn_probability is not None:

        col2.metric(
            "Churn Probability",
            f"{churn_probability:.2%}"
        )

    col3.metric(
        "Customer ID",
        str(
            customer.get(
                "customer_id",
                selected_customer_index
            )
        )
    )

    st.caption(
        "Churn probability is a model estimate, not a guarantee "
        "of future customer behavior."
    )

    # --------------------------------------------------
    # 6. GENERATE RECOMMENDATIONS
    # --------------------------------------------------

    st.divider()

    st.subheader("Generate Business Actions")

    if st.button(
        "✨ Generate Recommendations",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Analyzing customer risk factors and SHAP explanations..."
            ):

                X = cleaned_df[
                    ml_results["features"]
                ].copy()

                shap_results = generate_shap_explanations(
                    model=model_result["final_model"],
                    X=X,
                    customer_index=selected_customer_index
                )

                individual_df = shap_results[
                    "individual_explanation"
                ]

                customer_data = cleaned_df.loc[
                    selected_customer_index
                ]

                recommendations = generate_recommendations(
                    customer_data=customer_data,
                    individual_explanation=individual_df,
                    risk_category=risk_category
                )

                st.session_state["business_recommendations"] = {
                    "model_name": selected_model,
                    "customer_index": selected_customer_index,
                    "recommendations": recommendations
                }

                st.success(
                    "Business recommendation analysis completed!"
                )

        except Exception as error:

            st.error(
                f"Unable to generate recommendations: {error}"
            )

    # --------------------------------------------------
    # 7. LOAD SAVED RECOMMENDATIONS
    # --------------------------------------------------

    saved_results = st.session_state.get(
        "business_recommendations"
    )

    if (
        saved_results is None
        or saved_results["model_name"] != selected_model
        or saved_results["customer_index"] != selected_customer_index
    ):

        st.info(
            "Generate recommendations to see suggested business actions."
        )

        return

    recommendations = saved_results["recommendations"]

    # --------------------------------------------------
    # 8. RECOMMENDATION SUMMARY
    # --------------------------------------------------

    st.divider()

    st.header("Recommendation Overview")

    high_count = sum(
        item["priority"] == "High"
        for item in recommendations
    )

    medium_count = sum(
        item["priority"] == "Medium"
        for item in recommendations
    )

    low_count = sum(
        item["priority"] == "Low"
        for item in recommendations
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Actions",
        len(recommendations)
    )

    col2.metric(
        "High Priority",
        high_count
    )

    col3.metric(
        "Medium Priority",
        medium_count
    )

    col4.metric(
        "Low Priority",
        low_count
    )

    # --------------------------------------------------
    # 9. DISPLAY RECOMMENDATION CARDS
    # --------------------------------------------------

    st.divider()

    st.header("Recommended Business Actions")

    if recommendations:

        st.caption(
            "Actions are generated by matching features that increase "
            "predicted churn risk with the current business rules."
        )

        priority_order = {
            "High": 0,
            "Medium": 1,
            "Low": 2
        }

        sorted_recommendations = sorted(
            recommendations,
            key=lambda item: priority_order.get(
                item["priority"], 3
            )
        )

        for index, recommendation in enumerate(
            sorted_recommendations,
            start=1
        ):

            with st.container(border=True):

                col1, col2 = st.columns([3, 1])

                with col1:

                    st.markdown(
                        f"### {index}. {recommendation['category']}"
                    )

                with col2:

                    priority = recommendation["priority"]

                    if priority == "High":
                        st.error("HIGH PRIORITY")

                    elif priority == "Medium":
                        st.warning("MEDIUM PRIORITY")

                    else:
                        st.info("LOW PRIORITY")

                st.write(
                    recommendation["recommendation"]
                )

                st.divider()

                st.markdown("**Why was this recommended?**")

                col1, col2 = st.columns(2)

                col1.write(
                    f"**Triggering Feature:** "
                    f"{recommendation['triggering_feature']}"
                )

                col2.write(
                    f"**Original Feature Value:** "
                    f"{recommendation['feature_value']}"
                )

                st.caption(
                    f"SHAP contribution: "
                    f"{recommendation['shap_value']:.4f}"
                )

    else:

        st.info(
            "No matching recommendations were identified "
            "using the current business rules and SHAP explanation."
        )

    # --------------------------------------------------
    # 10. EXPORT RECOMMENDATIONS
    # --------------------------------------------------

    if recommendations:

        st.divider()

        st.subheader("Export Recommendation Report")

        export_df = pd.DataFrame(
            sorted_recommendations
        )

        export_df.insert(
            0,
            "Customer ID",
            customer.get(
                "customer_id",
                selected_customer_index
            )
        )

        export_df.insert(
            1,
            "Risk Category",
            risk_category
        )

        export_df.insert(
            2,
            "Churn Probability",
            churn_probability
        )

        csv_data = export_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Recommendation Report",
            data=csv_data,
            file_name="cognivis_business_recommendations.csv",
            mime="text/csv",
            use_container_width=True
        )

    # --------------------------------------------------
    # 11. FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "COGNIVIS | Business Action Center"
    )
