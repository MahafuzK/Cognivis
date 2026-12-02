
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


CLASSIFICATION_MODELS = {
    "logistic_regression": LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
),

    "random_forest": RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
),
}


def get_classification_model(model_name):
    """
    Return a fresh instance of the requested model.
    """

    if model_name not in CLASSIFICATION_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    # Return a fresh, unfitted model instance
    return CLASSIFICATION_MODELS[model_name].__class__(
        **CLASSIFICATION_MODELS[model_name].get_params()
    )
