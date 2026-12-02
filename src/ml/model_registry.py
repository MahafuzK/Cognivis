
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


CLASSIFICATION_MODELS = {

    "logistic_regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "decision_tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),

    "xgboost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss"
    ),

    "svm": SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42
    )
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
