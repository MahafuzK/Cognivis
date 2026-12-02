
import pandas as pd


def generate_insights(df):
    """
    Generate data-driven business insights
    from any structured business dataset.
    """

    insights = []

    # 1. Analyze categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    for column in categorical_columns:

        counts = df[column].value_counts()

        if counts.empty:
            continue

        top_category = counts.index[0]
        top_percentage = (
            counts.iloc[0] / counts.sum()
        ) * 100

        insights.append({
            "type": "categorical",
            "column": column,
            "message": (
                f"'{top_category}' is the most common "
                f"value in '{column}', representing "
                f"{top_percentage:.1f}% of non-missing records."
            )
        })

    # 2. Analyze numerical columns
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        mean_value = series.mean()
        median_value = series.median()

        if mean_value > median_value * 1.2:
            message = (
                f"'{column}' has a mean noticeably higher "
                "than its median, suggesting a right-skewed "
                "distribution or high-value observations."
            )

        elif mean_value < median_value * 0.8:
            message = (
                f"'{column}' has a mean noticeably lower "
                "than its median, suggesting a left-skewed "
                "distribution or low-value observations."
            )

        else:
            message = (
                f"'{column}' has a mean and median "
                "that are relatively close."
            )

        insights.append({
            "type": "numerical",
            "column": column,
            "message": message
        })

    # 3. Analyze strong numerical correlations
    if len(numeric_columns) >= 2:

        correlation = df[numeric_columns].corr()

        for i in range(len(numeric_columns)):
            for j in range(i + 1, len(numeric_columns)):

                col1 = numeric_columns[i]
                col2 = numeric_columns[j]

                value = correlation.loc[col1, col2]

                if abs(value) >= 0.7:

                    direction = (
                        "positive" if value > 0
                        else "negative"
                    )

                    insights.append({
                        "type": "correlation",
                        "column": f"{col1} and {col2}",
                        "message": (
                            f"'{col1}' and '{col2}' have a "
                            f"strong {direction} linear "
                            f"correlation ({value:.2f})."
                        )
                    })

    return insights
