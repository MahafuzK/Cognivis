
import pandas as pd
from sklearn.base import clone

from src.ml.preprocessor import prepare_features
from src.ml.trainer import train_classification_model
from src.ml.evaluator import evaluate_classification_model


def assign_risk_category(probability):
    """Convert churn probability into a business-friendly risk category."""

    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    else:
        return "Low"


def run_classification(
    df,
    target_column,
    model_names=None,
    exclude_columns=None
):
    """
    Run classification, evaluate models, and generate
    customer-level predictions.
    """

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if model_names is None:
        model_names = [
            "logistic_regression",
            "random_forest"
        ]

    # Step 1: Prepare features and target
    X, y, preprocessor = prepare_features(
        df,
        target_column,
        exclude_columns=exclude_columns
    )

    if y.nunique() != 2:
        raise ValueError(
            "The current prediction workspace supports "
            "binary classification only."
        )

    if y.isnull().any():
        raise ValueError(
            "Target column contains missing values."
        )

    if y.value_counts().min() < 5:
        raise ValueError(
            "Each target class needs at least 5 records."
        )

    model_results = {}

    # Step 2: Train and evaluate selected models
    for model_name in model_names:

        model, X_train, X_test, y_train, y_test = (
            train_classification_model(
                X,
                y,
                preprocessor,
                model_name
            )
        )

        # Step 3: Evaluate on unseen test records
        metrics = evaluate_classification_model(
            model,
            X_test,
            y_test
        )

        test_predictions = model.predict(X_test)

        # Step 4: Refit a fresh model on the complete dataset
        final_model = clone(model)
        final_model.fit(X, y)

        # Step 5: Generate predictions for all customers
        customer_predictions = df.copy()

        predicted_labels = final_model.predict(X)

        customer_predictions["predicted_status"] = (
            predicted_labels
        )

        if hasattr(final_model, "predict_proba"):

            probabilities = final_model.predict_proba(X)

            classes = final_model.named_steps[
                "classifier"
            ].classes_

            # For churn datasets, class 1 represents churn
            positive_class = 1 if 1 in classes else classes[-1]

            positive_index = list(classes).index(
                positive_class
            )

            churn_probabilities = probabilities[
                :, positive_index
            ]

            customer_predictions["churn_probability"] = (
                churn_probabilities
            )

            customer_predictions["risk_category"] = [
                assign_risk_category(probability)
                for probability in churn_probabilities
            ]

        else:
            customer_predictions["churn_probability"] = None
            customer_predictions["risk_category"] = "Unavailable"

        # Step 6: Store results
        model_results[model_name] = {
            "model": model,
            "final_model": final_model,
            "metrics": metrics,
            "predictions": test_predictions,
            "actual_values": y_test,
            "customer_predictions": customer_predictions,
            "training_records": len(X_train),
            "testing_records": len(X_test),
            "scoring_records": len(X)
        }

    return {
        "target_column": target_column,
        "features": X.columns.tolist(),
        "total_records": len(df),
        "models": model_results
    }
