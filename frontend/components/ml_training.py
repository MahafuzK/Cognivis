
import streamlit as st
import pandas as pd
import plotly.express as px

from frontend.utils.api_client import train_models


def render_ml_training(cleaned_df):
    """Render the Cognivis ML Studio using FastAPI."""

    st.title("🤖 ML Studio")

    st.caption(
        "Train, evaluate and compare machine learning models "
        "to discover the best-performing model for your dataset."
    )

    st.divider()

    # --------------------------------------------------
    # 1. TRAINING CONFIGURATION
    # --------------------------------------------------

    st.subheader("Training Configuration")

    binary_target_columns = [
        column
        for column in cleaned_df.columns
        if cleaned_df[column].nunique(dropna=True) == 2
    ]

    if not binary_target_columns:
        st.warning(
            "No binary target column was found. "
            "A classification target containing two classes is required."
        )
        return

    default_target = (
        "churn"
        if "churn" in binary_target_columns
        else binary_target_columns[0]
    )

    col1, col2 = st.columns(2)

    with col1:
        target_column = st.selectbox(
            "Prediction Target",
            options=binary_target_columns,
            index=binary_target_columns.index(default_target),
            key="ml_target_column"
        )

    with col2:
        st.metric(
            "Available Records",
            f"{len(cleaned_df):,}"
        )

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
        "Exclude Features",
        options=[
            column
            for column in cleaned_df.columns
            if column != target_column
        ],
        default=suggested_exclusions,
        key="ml_exclude_columns",
        help="Remove identifiers or columns that should not be used for training."
    )

    available_features = [
        column
        for column in cleaned_df.columns
        if column != target_column
        and column not in exclude_columns
    ]

    st.caption(
        f"Selected target: {target_column} | "
        f"Features available for training: {len(available_features)}"
    )

    st.divider()

    # --------------------------------------------------
    # 2. MODEL SELECTION
    # --------------------------------------------------

    st.subheader("Select Machine Learning Models")

    model_options = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "svm"
    ]

    selected_models = st.multiselect(
        "Choose models to train",
        options=model_options,
        default=model_options,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
        key="ml_selected_models"
    )

    model_descriptions = {
        "logistic_regression": "Linear classification baseline",
        "decision_tree": "Rule-based tree classifier",
        "random_forest": "Ensemble of decision trees",
        "xgboost": "Gradient boosting classifier",
        "svm": "Support Vector Machine classifier"
    }

    if selected_models:
        cols = st.columns(min(len(selected_models), 3))

        for index, model_name in enumerate(selected_models):
            with cols[index % len(cols)]:
                with st.container(border=True):
                    st.markdown(
                        f"**{model_name.replace('_', ' ').title()}**"
                    )
                    st.caption(model_descriptions[model_name])
    else:
        st.info("Select at least one model to continue.")

    st.divider()

    # --------------------------------------------------
    # 3. TRAINING ACTION THROUGH FASTAPI
    # --------------------------------------------------

    if st.button(
        "🚀 Train & Evaluate Models",
        type="primary",
        use_container_width=True,
        disabled=not selected_models or not available_features
    ):

        target_values = set(
            cleaned_df[target_column].dropna().unique()
        )

        if cleaned_df[target_column].isnull().any():
            st.error(
                "The selected target contains missing values. "
                "Resolve them before training."
            )

        elif target_values != {0, 1}:
            st.error(
                "The current ML engine expects the target "
                "to be encoded as 0 and 1."
            )

        else:
            try:
                with st.spinner(
                    "Training models through Cognivis API..."
                ):

                    ml_results = train_models(
                        target_column=target_column,
                        model_names=selected_models,
                        exclude_columns=exclude_columns
                    )

                if ml_results.get("status") != "success":
                    raise ValueError(
                        "The backend could not complete model training."
                    )

                st.session_state["ml_results"] = ml_results

                st.session_state["ml_training_config"] = {
                    "target_column": target_column,
                    "selected_models": selected_models.copy(),
                    "exclude_columns": exclude_columns.copy()
                }

                # Clear previous explanations and recommendations
                for key in [
                    "shap_results",
                    "business_recommendations",
                    "selected_prediction_model",
                    "selected_explainability_customer"
                ]:
                    st.session_state.pop(key, None)

                st.success(
                    "All selected models were trained successfully!"
                )

            except Exception as error:
                st.error(
                    f"Unable to train models: {error}"
                )

    # --------------------------------------------------
    # 4. LOAD TRAINING RESULTS
    # --------------------------------------------------

    ml_results = st.session_state.get("ml_results")

    training_config = st.session_state.get(
        "ml_training_config"
    )

    if ml_results is None or training_config is None:
        st.info(
            "Configure your training settings and click "
            "'Train & Evaluate Models' to see results."
        )
        return

    if (
        training_config["target_column"] != target_column
        or set(training_config["selected_models"])
        != set(selected_models)
        or set(training_config["exclude_columns"])
        != set(exclude_columns)
    ):
        st.warning(
            "Your training configuration has changed. "
            "Train the models again to update the results."
        )
        return

    models = ml_results.get("models", {})

    if not models:
        st.warning("No model results are available.")
        return

    # --------------------------------------------------
    # 5. TRAINING SUMMARY
    # --------------------------------------------------

    st.divider()

    st.header("Training Results")

    first_model = next(iter(models.values()))

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Models Trained", len(models))

    col2.metric(
        "Training Records",
        f"{first_model['training_records']:,}"
    )

    col3.metric(
        "Testing Records",
        f"{first_model['testing_records']:,}"
    )

    col4.metric("Cross Validation", "5-Fold")

    st.success(
        f"Training completed for target: {target_column}"
    )

    # --------------------------------------------------
    # 6. MODEL COMPARISON DATA
    # --------------------------------------------------

    comparison_rows = []

    for model_name, model_result in models.items():

        metrics = model_result["metrics"]
        cv = model_result["cross_validation"]

        comparison_rows.append({
            "Model": model_name.replace("_", " ").title(),
            "Test Accuracy": metrics["accuracy"],
            "CV Accuracy": cv["accuracy"]["mean"],
            "CV Precision": cv["precision"]["mean"],
            "CV Recall": cv["recall"]["mean"],
            "CV F1-score": cv["f1"]["mean"],
            "CV ROC-AUC": cv["roc_auc"]["mean"]
        })

    comparison_df = pd.DataFrame(comparison_rows)

    # --------------------------------------------------
    # 7. RESULTS TABS
    # --------------------------------------------------

    comparison_tab, validation_tab, evaluation_tab = st.tabs([
        "📊 Model Comparison",
        "🔄 Cross-Validation",
        "🔍 Detailed Evaluation"
    ])

    # --------------------------------------------------
    # TAB 1: MODEL COMPARISON
    # --------------------------------------------------

    with comparison_tab:

        st.subheader("Model Performance Comparison")

        st.caption(
            "Compare test-set accuracy and average "
            "cross-validation performance."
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

        st.divider()

        st.subheader("Performance Visualization")

        selected_metric = st.selectbox(
            "Select evaluation metric",
            options=[
                "Test Accuracy",
                "CV Accuracy",
                "CV Precision",
                "CV Recall",
                "CV F1-score"
            ],
            key="ml_comparison_metric"
        )

        fig = px.bar(
            comparison_df,
            x="Model",
            y=selected_metric,
            color="Model",
            text=comparison_df[selected_metric].apply(
                lambda value: f"{value:.1%}"
            ),
            title=f"{selected_metric} Comparison"
        )

        fig.update_layout(
            yaxis_title="Score",
            xaxis_title="Model",
            yaxis_range=[0, 1]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------------
    # TAB 2: CROSS VALIDATION
    # --------------------------------------------------

    with validation_tab:

        st.subheader("Five-Fold Cross-Validation")

        st.caption(
            "Cross-validation evaluates model performance "
            "across five different validation folds."
        )

        cv_rows = []

        for model_name, model_result in models.items():

            cv = model_result["cross_validation"]

            cv_rows.append({
                "Model": model_name.replace("_", " ").title(),
                "Accuracy": cv["accuracy"]["mean"],
                "Precision": cv["precision"]["mean"],
                "Recall": cv["recall"]["mean"],
                "F1-score": cv["f1"]["mean"],
                "ROC-AUC": cv["roc_auc"]["mean"]
            })

        cv_df = pd.DataFrame(cv_rows)

        st.dataframe(
            cv_df.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-score": "{:.2%}",
                "ROC-AUC": "{:.3f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "These values are averages across the five validation folds. "
            "They provide a more complete view than a single train-test split."
        )

    # --------------------------------------------------
    # TAB 3: DETAILED MODEL EVALUATION
    # --------------------------------------------------

    with evaluation_tab:

        st.subheader("Individual Model Evaluation")

        selected_model = st.selectbox(
            "Select model to inspect",
            options=list(models.keys()),
            format_func=lambda name: name.replace(
                "_", " "
            ).title(),
            key="ml_detail_model"
        )

        model_result = models[selected_model]
        metrics = model_result["metrics"]

        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        col2.metric("Precision", f"{metrics['precision']:.2%}")
        col3.metric("Recall", f"{metrics['recall']:.2%}")
        col4.metric("F1-score", f"{metrics['f1_score']:.2%}")

        if metrics.get("roc_auc") is not None:
            st.metric(
                "ROC-AUC",
                f"{metrics['roc_auc']:.3f}"
            )
        else:
            st.caption(
                "ROC-AUC is not available for this evaluation."
            )

        st.divider()

        # Confusion matrix
        st.subheader("Confusion Matrix")

        confusion_matrix = metrics.get("confusion_matrix")

        if confusion_matrix is not None:

            confusion_df = pd.DataFrame(
                confusion_matrix,
                index=["Actual 0", "Actual 1"],
                columns=["Predicted 0", "Predicted 1"]
            )

            fig = px.imshow(
                confusion_df,
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
                title="Actual vs Predicted"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Class 0 represents the negative class and class 1 "
                "represents the positive class."
            )

        else:
            st.info(
                "Confusion matrix is not available in the API response."
            )

        st.divider()

        # Customer predictions returned by FastAPI
        st.subheader("Customer Predictions")

        prediction_records = model_result.get("predictions", [])

        if prediction_records:

            prediction_df = pd.DataFrame(prediction_records)

            st.dataframe(
                prediction_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Customer Predictions",
                data=prediction_df.to_csv(index=False),
                file_name=f"{selected_model}_predictions.csv",
                mime="text/csv"
            )

        else:
            st.info(
                "Customer predictions are not available for this model."
            )

        st.caption(
            f"Training records: {model_result['training_records']:,} | "
            f"Testing records: {model_result['testing_records']:,} | "
            f"Scoring records: {model_result['scoring_records']:,}"
        )

    # --------------------------------------------------
    # 8. FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "COGNIVIS | Machine Learning Studio"
    )
