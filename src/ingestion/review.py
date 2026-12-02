
def generate_review(raw_df, cleaned_df, cleaning_report, classifications):
    """
    Prepare a summary for user review before approving cleaned data.
    """

    review = {
        "approval_required": True,
        "approved": False,

        "raw_rows": len(raw_df),
        "cleaned_rows": len(cleaned_df),

        "columns": list(cleaned_df.columns),

        "duplicates_removed":
            cleaning_report["duplicates_removed"],

        "missing_values_handled":
            cleaning_report["missing_values_filled"],

        "outliers_detected":
            cleaning_report["outliers_detected"],

        "unknown_columns": [
            column
            for column, details in classifications.items()
            if details["category"] == "unknown"
        ]
    }

    return review


def approve_cleaned_data(review):
    """
    Mark the cleaned dataset as approved by the user.
    """

    review["approved"] = True

    return review
