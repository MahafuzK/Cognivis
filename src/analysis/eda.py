
import pandas as pd


def analyze_dataset(df):
    """
    Perform generic exploratory data analysis
    on any structured business dataset.
    """

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    # 1. Separate numerical and categorical columns
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # 2. Generate numerical statistics
    numeric_summary = {}

    for column in numeric_columns:
        numeric_summary[column] = {
            "mean": round(df[column].mean(), 2),
            "median": round(df[column].median(), 2),
            "minimum": df[column].min(),
            "maximum": df[column].max(),
            "standard_deviation": round(
                df[column].std(), 2
            )
        }

    # 3. Analyze categorical columns
    categorical_summary = {}

    for column in categorical_columns:
        categorical_summary[column] = {
            "unique_values": int(df[column].nunique()),
            "most_common": (
                df[column].mode().iloc[0]
                if not df[column].mode().empty
                else None
            ),
            "value_counts": (
                df[column].value_counts()
                .head(10)
                .to_dict()
            )
        }

    # 4. Calculate numerical correlations
    correlation_matrix = {}

    if len(numeric_columns) >= 2:
        correlation_matrix = (
            df[numeric_columns]
            .corr()
            .round(2)
            .to_dict()
        )

    # 5. Prepare final EDA result
    result = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "correlations": correlation_matrix
    }

    return result
