
import pandas as pd


ALLOWED_MISSING_STRATEGIES = {
    "preserve_missing",
    "median",
    "mean",
    "mode",
    "drop_rows"
}


def clean_dataset(df, cleaning_overrides=None):
    """
    Clean a copy of the dataset.

    Supports user-defined missing-value strategies.

    Original dataset remains unchanged.
    """

    cleaned_df = df.copy()

    if cleaning_overrides is None:
        cleaning_overrides = {}

    report = {
        "original_rows": len(cleaned_df),
        "duplicates_removed": 0,
        "missing_values_filled": {},
        "missing_values_preserved": {},
        "rows_removed_for_missing_values": {},
        "outliers_detected": {},
        "final_rows": 0
    }

    # 1. Remove duplicate records

    duplicate_count = int(cleaned_df.duplicated().sum())

    cleaned_df = cleaned_df.drop_duplicates()

    report["duplicates_removed"] = duplicate_count

    # 2. Handle missing values

    for column in cleaned_df.columns:

        missing_count = int(cleaned_df[column].isna().sum())

        if missing_count == 0:
            continue

        if cleaned_df[column].isna().all():

            strategy = cleaning_overrides.get(
                column,
                "preserve_missing"
            )

            if strategy not in ALLOWED_MISSING_STRATEGIES:
                raise ValueError(
                    f"Unsupported missing-value strategy: {strategy}"
                )

            if strategy == "drop_rows":

                cleaned_df = cleaned_df.dropna(
                    subset=[column]
                )

                report["rows_removed_for_missing_values"][column] = (
                    missing_count
                )

            else:

                report["missing_values_preserved"][column] = {
                    "count": missing_count,
                    "method": "preserve_missing"
                }

            continue

        strategy = cleaning_overrides.get(column)

        if strategy is None:

            # Default automatic cleaning behavior
            if pd.api.types.is_numeric_dtype(cleaned_df[column]):
                strategy = "median"
            else:
                strategy = "mode"

        if strategy not in ALLOWED_MISSING_STRATEGIES:
            raise ValueError(
                f"Unsupported missing-value strategy: {strategy}"
            )

        # Preserve missing values
        if strategy == "preserve_missing":

            report["missing_values_preserved"][column] = {
                "count": missing_count,
                "method": "preserve_missing"
            }

        # Fill using median
        elif strategy == "median":

            if not pd.api.types.is_numeric_dtype(cleaned_df[column]):
                raise ValueError(
                    f"Median strategy requires a numeric column: {column}"
                )

            fill_value = cleaned_df[column].median()

            cleaned_df[column] = cleaned_df[column].fillna(fill_value)

            report["missing_values_filled"][column] = {
                "count": missing_count,
                "method": "median"
            }

        # Fill using mean
        elif strategy == "mean":

            if not pd.api.types.is_numeric_dtype(cleaned_df[column]):
                raise ValueError(
                    f"Mean strategy requires a numeric column: {column}"
                )

            fill_value = cleaned_df[column].mean()

            cleaned_df[column] = cleaned_df[column].fillna(fill_value)

            report["missing_values_filled"][column] = {
                "count": missing_count,
                "method": "mean"
            }

        # Fill using mode
        elif strategy == "mode":

            modes = cleaned_df[column].mode()

            if modes.empty:
                report["missing_values_preserved"][column] = {
                    "count": missing_count,
                    "method": "preserve_missing"
                }
                continue

            fill_value = modes.iloc[0]

            cleaned_df[column] = cleaned_df[column].fillna(fill_value)

            report["missing_values_filled"][column] = {
                "count": missing_count,
                "method": "mode"
            }

        # Remove rows with missing values
        elif strategy == "drop_rows":

            cleaned_df = cleaned_df.dropna(
                subset=[column]
            )

            report["rows_removed_for_missing_values"][column] = (
                missing_count
            )

    # 3. Detect numeric outliers using IQR

    for column in cleaned_df.select_dtypes(
        include="number"
    ).columns:

        q1 = cleaned_df[column].quantile(0.25)
        q3 = cleaned_df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            (
                (cleaned_df[column] < lower_bound) |
                (cleaned_df[column] > upper_bound)
            ).sum()
        )

        report["outliers_detected"][column] = outlier_count

    report["final_rows"] = len(cleaned_df)

    return cleaned_df, report
