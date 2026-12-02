
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from src.ml.model_registry import get_classification_model

def train_logistic_regression(X, y, preprocessor):
    """
    Train a Logistic Regression classification model.
    """

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Combine preprocessing and model training
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train the model
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test



from sklearn.ensemble import RandomForestClassifier


def train_random_forest(X, y, preprocessor):
    """
    Train a Random Forest classification model.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def train_classification_model(X, y, preprocessor, model_name):
    """
    Train a selected classification model.
    """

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

    # Train
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test
