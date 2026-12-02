
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_features(df, target_column, exclude_columns=None):
    """
    Prepare input features and target for machine learning.

    Parameters:
        df: Input pandas DataFrame.
        target_column: Name of the target column.
        exclude_columns: Columns to exclude from model training.

    Returns:
        X: Input features.
        y: Target variable.
        preprocessor: Scikit-learn preprocessing pipeline.
    """

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if exclude_columns is None:
        exclude_columns = []

    # Separate input features and target
    X = df.drop(
        columns=[target_column] + exclude_columns,
        errors="ignore"
    ).copy()

    y = df[target_column].copy()

    # Identify numeric and categorical columns
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numeric preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing pipelines
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return X, y, preprocessor
