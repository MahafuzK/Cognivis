
import streamlit as st
import pandas as pd
import plotly.express as px

from src.ml.engine import run_classification
from src.ml.explainer import generate_shap_explanations
from src.recommendations.engine import generate_recommendations


def render_ml_workspace(cleaned_df):
    """Render model training, evaluation and customer predictions."""

    st.divider()
    st.header("Machine Learning")

    st.write(
        "Train classification models on your approved dataset "
        "and compare their evaluation results."
    )

    # --------------------------------------------------
    # 1. TARGET COLUMN SELECTION
    # --------------------------------------------------

    binary_target_columns = [
        column
        for column in cleaned_df.columns
        if cleaned_df[column].nunique(dropna=True) == 2
    ]

    if not binary_target_columns:
        st.warning(
            "No binary target column was found. "
            "Select a target with two classes."
        )
        return

    default_target = (
        "churn" if "churn" in binary_target_columns
        else binary_target_columns[0]
    )

    target_column = st.selectbox(
        "Select prediction target",
        options=binary_target_columns,
        index=binary_target_columns.index(default_target),
        key="ml_target_column"
    )

    # --------------------------------------------------
    # 2. FEATURE EXCLUSION
    # --------------------------------------------------

    suggested_exclusions = [
        column
        for column in [
            "customer_id",
            "customer_name",
            "last_recharge_date"
        ]
        if column in cleaned_df.columns
        and column != target_column
    ]

    exclude_columns = st.multiselect(
        "Exclude columns from model training",
        options=[
            column for column in cleaned_df.columns
            if column != target_column
        ],
        default=suggested_exclusions,
        key="ml_exclude_columns"
    )

    # --------------------------------------------------
    # 3. MODEL SELECTION
    # --------------------------------------------------

    model_options = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "svm"
    ]

    selected_models = st.multiselect(
        "Select models to train",
        options=model_options,
        default=model_options,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
        key="ml_selected_models"
    )

    # --------------------------------------------------
    # 4. TRAIN MODELS
    # --------------------------------------------------

    if st.button(
        "Train & Evaluate Models",
        type="primary",
        disabled=not selected_models
    ):

        target_values = set(
            cleaned_df[target_column].dropna().unique()
        )

        if target_values != {0, 1}:

            st.error(
                "The current ML workspace expects a target "
                "encoded as 0 and 1."
            )

        else:

            try:

                with st.spinner(
                    "Training and evaluating models..."
                ):

                    ml_results = run_classification(
                        df=cleaned_df,
                        target_column=target_column,
                        model_names=selected_models,
                        exclude_columns=exclude_columns
                    )

                st.session_state["ml_results"] = ml_results

                st.session_state.pop("shap_results", None)

                st.success(
                    "Models trained and evaluated successfully!"
                )

            except Exception as error:

                st.error(
                    f"Unable to train models: {error}"
                )

    # --------------------------------------------------
    # 5. DISPLAY MODEL RESULTS
    # --------------------------------------------------

    ml_results = st.session_state.get("ml_results")

    if (
        ml_results is None
        or ml_results["target_column"] != target_column
    ):
        return

    if set(ml_results["models"]) != set(selected_models):
        st.info(
            "Your model selection has changed. "
            "Train the selected models again."
        )
        return

    st.divider()
    st.subheader("Model Performance")

    # --------------------------------------------------
    # 5A. MODEL COMPARISON WITH CROSS-VALIDATION
    # --------------------------------------------------

    comparison_rows = []

    for model_name, model_result in ml_results["models"].items():

        metrics = model_result["metrics"]
        cv = model_result["cross_validation"]

        comparison_rows.append({
            "Model": model_name.replace(
                "_", " "
            ).title(),
            "Test Accuracy": metrics["accuracy"],
            "CV Accuracy": cv["accuracy"]["mean"],
            "CV Precision": cv["precision"]["mean"],
            "CV Recall": cv["recall"]["mean"],
            "CV F1-score": cv["f1"]["mean"],
            "CV ROC-AUC": cv["roc_auc"]["mean"]
        })

    comparison_df = pd.DataFrame(comparison_rows)

    st.write("### Model Comparison")

    st.caption(
        "CV = 5-fold cross-validation. "
        "Scores are averages across five validation folds."
    )

    st.dataframe(
        comparison_df.style.format({
            "Test Accuracy": "{:.2%}",
            "CV Accuracy": "{:.2%}",
            "CV Precision": "{:.2%}",
            "CV Recall": "{:.2%}",
            "CV F1-score": "{:.2%}",
            "CV ROC-AUC": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # 5B. INDIVIDUAL MODEL RESULTS
    # --------------------------------------------------

    for model_name, model_result in ml_results["models"].items():

        st.markdown(
            f"### {model_name.replace('_', ' ').title()}"
        )

        metrics = model_result["metrics"]

        metric_columns = st.columns(4)

        metric_columns[0].metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

        metric_columns[1].metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        metric_columns[2].metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        metric_columns[3].metric(
            "F1-score",
            f"{metrics['f1_score']:.2%}"
        )

        if metrics["roc_auc"] is not None:
            st.write(
                f"ROC-AUC: {metrics['roc_auc']:.3f}"
            )
        else:
            st.write("ROC-AUC: Not available")

        # Confusion matrix
        st.write("Confusion matrix:")

        confusion_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"]
        )

        st.dataframe(
            confusion_df,
            use_container_width=False
        )

        # Test-set predictions
        prediction_df = pd.DataFrame({
            "Dataset Row": model_result["actual_values"].index,
            "Actual": model_result["actual_values"].values,
            "Predicted": model_result["predictions"]
        })

        st.write("Test-set predictions:")

        st.dataframe(
            prediction_df,
            use_container_width=True
        )

        st.caption(
            f"Training records: {model_result['training_records']} | "
            f"Testing records: {model_result['testing_records']}"
        )

        st.divider()

    # --------------------------------------------------
    # 6. CUSTOMER PREDICTION WORKSPACE
    # --------------------------------------------------

    st.header("Customer Prediction Workspace")

    st.caption(
        "Customer scores below are generated by models "
        "refitted on the complete approved dataset. "
        "They are not independent test-set predictions."
    )

    available_models = list(ml_results["models"].keys())

    selected_prediction_model = st.selectbox(
        "Select model for customer scoring",
        options=available_models,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
        key="prediction_model"
    )

    model_result = ml_results["models"][
        selected_prediction_model
    ]

    customer_df = model_result["customer_predictions"].copy()

    # --------------------------------------------------
    # 7. RISK SUMMARY
    # --------------------------------------------------

    st.subheader("Customer Risk Summary")

    risk_counts = (
        customer_df["risk_category"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", len(customer_df))
    col2.metric("High Risk", int(risk_counts["High"]))
    col3.metric("Medium Risk", int(risk_counts["Medium"]))
    col4.metric("Low Risk", int(risk_counts["Low"]))

    # Risk distribution chart
    risk_chart_df = risk_counts.reset_index()
    risk_chart_df.columns = ["Risk Category", "Customers"]

    fig = px.bar(
        risk_chart_df,
        x="Risk Category",
        y="Customers",
        title="Customer Risk Distribution",
        color="Risk Category"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # 8. CUSTOMER FILTER
    # --------------------------------------------------

    st.subheader("Customer-Level Predictions")

    risk_filter = st.multiselect(
        "Filter by risk category",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key="customer_risk_filter"
    )

    filtered_df = customer_df[
        customer_df["risk_category"].isin(risk_filter)
    ].copy()

    if "churn_probability" in filtered_df.columns:

        filtered_df = filtered_df.sort_values(
            "churn_probability",
            ascending=False
        )

        filtered_df["churn_probability"] = (
            filtered_df["churn_probability"] * 100
        ).round(2)

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    # --------------------------------------------------
    # 9. DOWNLOAD CUSTOMER PREDICTIONS
    # --------------------------------------------------

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Customer Predictions CSV",
        data=csv_data,
        file_name="cognivis_customer_predictions.csv",
        mime="text/csv"
    )

    # --------------------------------------------------
    # 10. SHAP EXPLAINABILITY
    # --------------------------------------------------

    st.divider()
    st.header("Why Are Customers at Risk?")

    st.write(
        "Understand which customer attributes influence "
        "the model's churn predictions using SHAP."
    )

    # Select customer
    customer_indices = customer_df.index.tolist()

    selected_customer_index = st.selectbox(
        "Select a customer to explain",
        options=customer_indices,
        format_func=lambda index: (
            str(customer_df.loc[index, "customer_id"])
            if "customer_id" in customer_df.columns
            else f"Dataset Row {index}"
        ),
        key="shap_customer_index"
    )

    # Generate explanation
    if st.button(
        "Generate SHAP Explanation",
        type="primary"
    ):

        try:

            with st.spinner(
                "Calculating feature contributions..."
            ):

                final_model = model_result["final_model"]

                X = cleaned_df[
                    ml_results["features"]
                ].copy()

                shap_results = generate_shap_explanations(
                    model=final_model,
                    X=X,
                    customer_index=selected_customer_index
                )

                st.session_state["shap_results"] = {
                    "model_name": selected_prediction_model,
                    "customer_index": selected_customer_index,
                    "results": shap_results
                }

        except Exception as error:

            st.error(
                f"Unable to generate SHAP explanation: {error}"
            )

    # --------------------------------------------------
    # 11. DISPLAY SHAP EXPLANATION
    # --------------------------------------------------

    saved_shap = st.session_state.get("shap_results")

    if (
        saved_shap is not None
        and saved_shap["model_name"] == selected_prediction_model
        and saved_shap["customer_index"] == selected_customer_index
    ):

        shap_results = saved_shap["results"]

        # Global feature importance
        st.subheader("Global Feature Importance")

        global_df = shap_results["global_importance"]

        fig = px.bar(
            global_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Features Influencing Churn Predictions"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Individual customer explanation
        st.subheader("Individual Customer Explanation")

        individual_df = shap_results[
            "individual_explanation"
        ]

        st.dataframe(
            individual_df[
                [
                    "Feature",
                    "Feature Value",
                    "SHAP Value",
                    "Impact"
                ]
            ],
            use_container_width=True
        )

        # Visualize positive and negative contributions
        fig = px.bar(
            individual_df,
            x="SHAP Value",
            y="Feature",
            orientation="h",
            color="Impact",
            title="What Influenced This Customer's Prediction?"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------
        # 12. BUSINESS RECOMMENDATIONS
        # --------------------------------------------------

        st.divider()
        st.header("Business Recommendations")

        st.write(
            "Suggested business actions based on the customer's "
            "prediction and SHAP explanation."
        )

        customer_data = cleaned_df.loc[
            selected_customer_index
        ]

        risk_category = customer_df.loc[
            selected_customer_index,
            "risk_category"
        ]

        recommendations = generate_recommendations(
            customer_data=customer_data,
            individual_explanation=individual_df,
            risk_category=risk_category
        )

        if recommendations:

            st.caption(
                "Recommendations are generated from matching "
                "business rules and features contributing "
                "positively to the model's churn prediction."
            )

            for index, recommendation in enumerate(
                recommendations, start=1
            ):

                with st.container(border=True):

                    st.markdown(
                        f"**{index}. {recommendation['category']}**"
                    )

                    if recommendation["priority"] == "High":
                        st.error("High Priority")
                    else:
                        st.info("Medium Priority")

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
                "No applicable business recommendations were "
                "identified from the current SHAP explanation. "
                "This does not necessarily mean the customer "
                "has no business risks."
            )
