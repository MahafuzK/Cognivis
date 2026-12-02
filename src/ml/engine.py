
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from src.ml.preprocessor import prepare_features
from src.ml.trainer import train_classification_model
from src.ml.evaluator import evaluate_classification_model


SUPPORTED_MODELS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "svm"
]


def assign_risk_category(probability):
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    else:
        return "Low"


def evaluate_with_cross_validation(model, X, y):
    """Evaluate a model using stratified 5-fold cross-validation."""

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),
        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),
        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),
        "roc_auc": "roc_auc"
    }

    results = cross_validate(
        clone(model),
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False
    )

    return {
        metric: {
            "mean": results[f"test_{metric}"].mean(),
            "std": results[f"test_{metric}"].std()
        }
        for metric in scoring
    }


def run_classification(
    df,
    target_column,
    model_names=None,
    exclude_columns=None
):
    """Train, evaluate and compare classification models."""

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if model_names is None:
        model_names = SUPPORTED_MODELS.copy()

    invalid_models = [
        name for name in model_names
        if name not in SUPPORTED_MODELS
    ]

    if invalid_models:
        raise ValueError(
            f"Unsupported models: {invalid_models}"
        )

    if not model_names:
        raise ValueError("Select at least one model.")

    X, y, preprocessor = prepare_features(
        df,
        target_column,
        exclude_columns=exclude_columns
    )

    if y.isnull().any():
        raise ValueError("Target column contains missing values.")

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Encode the target as 0 (Not Churned) "
            "and 1 (Churned)."
        )

    if y.value_counts().min() < 5:
        raise ValueError(
            "Each target class needs at least 5 records "
            "for 5-fold cross-validation."
        )

    model_results = {}

    for model_name in model_names:

        # Step 1: Train and evaluate using the existing holdout split
        model, X_train, X_test, y_train, y_test = (
            train_classification_model(
                X,
                y,
                preprocessor,
                model_name
            )
        )

        metrics = evaluate_classification_model(
            model,
            X_test,
            y_test
        )

        test_predictions = model.predict(X_test)

        # Step 2: Perform 5-fold cross-validation
        cv_metrics = evaluate_with_cross_validation(
            model,
            X,
            y
        )

        # Step 3: Fit final model on all available records
        final_model = clone(model)
        final_model.fit(X, y)

        # Step 4: Generate customer-level predictions
        customer_predictions = df.copy()

        predicted_labels = final_model.predict(X)

        customer_predictions["predicted_status"] = (
            predicted_labels
        )

        probabilities = final_model.predict_proba(X)

        classes = final_model.named_steps[
            "classifier"
        ].classes_

        positive_index = list(classes).index(1)

        churn_probabilities = probabilities[:, positive_index]

        customer_predictions["churn_probability"] = (
            churn_probabilities
        )

        customer_predictions["risk_category"] = [
            assign_risk_category(probability)
            for probability in churn_probabilities
        ]

        # Step 5: Store results
        model_results[model_name] = {
            "model": model,
            "final_model": final_model,
            "metrics": metrics,
            "cross_validation": cv_metrics,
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
