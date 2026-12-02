
import pandas as pd


ALLOWED_CATEGORIES = {
    "customer_id",
    "name",
    "contact",
    "revenue",
    "billing",
    "usage",
    "tenure",
    "complaints",
    "churn",
    "date",
    "location",
    "demographics",
    "other"
}

ALLOWED_MISSING_STRATEGIES = {
    "preserve_missing",
    "median",
    "mean",
    "mode",
    "drop_rows"
}


def apply_feedback_corrections(
    df,
    classifications,
    instructions
):
    """
    Validate NLP-generated correction instructions.

    Returns:
        corrected_classifications
        cleaning_overrides
        correction_report

    This function prepares corrections. Actual missing-value
    handling will be performed by the cleaning pipeline.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    corrected_classifications = {
        column: details.copy()
        for column, details in classifications.items()
    }

    cleaning_overrides = {}
    correction_report = []

    available_columns = set(df.columns)

    for issue in instructions.get("issues", []):

        column = issue.get("column")
        action = issue.get("requested_action")

        # Validate column
        if not column or column not in available_columns:
            correction_report.append({
                "column": column,
                "status": "rejected",
                "reason": "Column does not exist in the dataset."
            })
            continue

        # Handle classification correction
        if action == "recategorize":

            category = issue.get("target_category")

            if category not in ALLOWED_CATEGORIES:
                correction_report.append({
                    "column": column,
                    "status": "rejected",
                    "reason": "Unsupported classification category."
                })
                continue

            if column not in corrected_classifications:
                correction_report.append({
                    "column": column,
                    "status": "rejected",
                    "reason": "Classification record not found."
                })
                continue

            old_category = corrected_classifications[column]["category"]

            corrected_classifications[column]["category"] = category
            corrected_classifications[column]["confidence"] = (
                "user_corrected"
            )

            correction_report.append({
                "column": column,
                "status": "accepted",
                "action": "recategorize",
                "old_category": old_category,
                "new_category": category
            })

        # Handle missing-value strategy correction
        elif action == "change_missing_strategy":

            strategy = issue.get("missing_strategy")

            if strategy not in ALLOWED_MISSING_STRATEGIES:
                correction_report.append({
                    "column": column,
                    "status": "rejected",
                    "reason": "Unsupported missing-value strategy."
                })
                continue

            cleaning_overrides[column] = strategy

            correction_report.append({
                "column": column,
                "status": "accepted",
                "action": "change_missing_strategy",
                "strategy": strategy
            })

        # Other actions are not implemented yet
        else:

            correction_report.append({
                "column": column,
                "status": "pending",
                "reason": f"Action '{action}' is not implemented yet."
            })

    return {
        "corrected_classifications": corrected_classifications,
        "cleaning_overrides": cleaning_overrides,
        "correction_report": correction_report
    }
