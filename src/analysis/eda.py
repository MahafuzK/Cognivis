
import pandas as pd


def is_identifier_column(column):
    """
    Identify columns that represent record identifiers
    rather than meaningful numerical business features.
    """

    name = str(column).lower().strip()

    identifier_names = {
        "id",
        "customer_id",
        "user_id",
        "account_id",
        "product_id",
        "transaction_id",
        "order_id",
        "employee_id",
        "record_id",
        "uuid",
        "guid",
        "phone",
        "mobile",
        "phone_number",
        "account_number",
        "postal_code",
        "zip_code"
    }

    if name in identifier_names:
        return True

    if name.endswith("_id") or name.startswith("id_"):
        return True

    return False


def analyze_dataset(df):
    """
    Perform generic exploratory data analysis
    on structured business datasets.
    """

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    # --------------------------------------------------
    # 1. IDENTIFY COLUMN TYPES
    # --------------------------------------------------

    all_numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Separate identifiers from meaningful numerical features
    identifier_columns = [
        column
        for column in df.columns
        if is_identifier_column(column)
    ]

    numeric_columns = [
        column
        for column in all_numeric_columns
        if column not in identifier_columns
    ]

    # --------------------------------------------------
    # 2. NUMERICAL STATISTICS
    # --------------------------------------------------

    numeric_summary = {}

    for column in numeric_columns:

        numeric_summary[column] = {
            "mean": round(df[column].mean(), 2),
            "median": round(df[column].median(), 2),
            "min": round(df[column].min(), 2),
            "max": round(df[column].max(), 2),
            "standard_deviation": round(
                df[column].std(), 2
            )
        }

    # --------------------------------------------------
    # 3. CATEGORICAL ANALYSIS
    # --------------------------------------------------

    categorical_summary = {}

    for column in categorical_columns:

        mode = df[column].mode()

        categorical_summary[column] = {
            "unique_values": int(
                df[column].nunique()
            ),

            "most_common": (
                mode.iloc[0]
                if not mode.empty
                else None
            ),

            "value_counts": (
                df[column]
                .value_counts()
                .head(10)
                .to_dict()
            )
        }

    # --------------------------------------------------
    # 4. CORRELATION ANALYSIS
    # --------------------------------------------------

    correlation_matrix = {}

    if len(numeric_columns) >= 2:

        correlation_matrix = (
            df[numeric_columns]
            .corr()
            .round(2)
            .to_dict()
        )

    # --------------------------------------------------
    # 5. FINAL EDA RESULT
    # --------------------------------------------------

    result = {

        "total_rows": len(df),

        "total_columns": len(df.columns),

        "numeric_columns": numeric_columns,

        "all_numeric_columns": all_numeric_columns,

        "identifier_columns": identifier_columns,

        "categorical_columns": categorical_columns,

        "numeric_summary": numeric_summary,

        "categorical_summary": categorical_summary,

        "correlations": correlation_matrix
    }

    return result
