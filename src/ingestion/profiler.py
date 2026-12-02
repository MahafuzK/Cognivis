import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate a comprehensive dataset profile."""

    if df.empty:
        raise ValueError("Dataset is empty.")

    profile = {
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {},
        "column_details": {},
        "numeric_summary": {},
        "categorical_summary": {}
    }

    for column in df.columns:
        series = df[column]

        profile["missing_values"][column] = {
            "count": int(series.isna().sum()),
            "percentage": round(series.isna().mean() * 100, 2)
        }

        profile["column_details"][column] = {
            "dtype": str(series.dtype),
            "unique_values": int(series.nunique()),
            "sample_values": series.dropna().head(5).tolist()
        }

        if pd.api.types.is_numeric_dtype(series):
            profile["numeric_summary"][column] = {
                "mean": round(float(series.mean()), 2)
                    if series.notna().any() else None,
                "median": float(series.median())
                    if series.notna().any() else None,
                "min": float(series.min())
                    if series.notna().any() else None,
                "max": float(series.max())
                    if series.notna().any() else None
            }

        else:
            profile["categorical_summary"][column] = {
                "top_values": series.value_counts()
                    .head(5).to_dict()
            }

    return profile