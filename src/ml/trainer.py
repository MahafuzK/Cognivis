
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.ml.model_registry import get_classification_model


def train_classification_model(
    X,
    y,
    preprocessor,
    model_name
):
    """
    Train any supported classification model.

    Supported models:
        - Logistic Regression
        - Decision Tree
        - Random Forest
        - XGBoost
        - SVM
    """

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Get selected model from registry
    classifier = get_classification_model(model_name)

    # Combine preprocessing and classifier
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train model
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test
