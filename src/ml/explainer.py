
import numpy as np
import pandas as pd
import shap


def generate_shap_explanations(
    model,
    X,
    customer_index=None,
    background_size=30,
    max_evals=200
):
    """
    Generate global and individual SHAP explanations
    using the model's preprocessed numerical features.
    """

    if X.empty:
        raise ValueError("Feature dataset is empty.")

    if not hasattr(model, "named_steps"):
        raise ValueError(
            "Expected a sklearn Pipeline with preprocessing."
        )

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    classes = list(classifier.classes_)

    if 1 not in classes:
        raise ValueError(
            "Class 1 must represent churn."
        )

    positive_class_index = classes.index(1)

    # Transform original data into numerical features
    transformed_X = preprocessor.transform(X)

    if hasattr(transformed_X, "toarray"):
        transformed_X = transformed_X.toarray()

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed_X,
        columns=feature_names,
        index=X.index
    )

    # Prediction function using the trained classifier
    def predict_churn_probability(data):

        probabilities = classifier.predict_proba(data)

        return probabilities[:, positive_class_index]

    # Background dataset
    background = transformed_df.sample(
        n=min(background_size, len(transformed_df)),
        random_state=42
    )

    # Create SHAP explainer
    masker = shap.maskers.Independent(
        background.to_numpy()
    )

    explainer = shap.Explainer(
        predict_churn_probability,
        masker,
        algorithm="permutation",
        feature_names=list(feature_names)
    )

    evaluation_count = max(
        max_evals,
        2 * len(feature_names) + 1
    )

    # Global explanations
    explanation_data = transformed_df.head(
        min(100, len(transformed_df))
    )

    shap_values = explainer(
        explanation_data.to_numpy(),
        max_evals=evaluation_count
    )

    # Global feature importance
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": np.abs(
            shap_values.values
        ).mean(axis=0)
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    # Individual customer explanation
    individual_explanation = None

    if customer_index is not None:

        if customer_index not in transformed_df.index:
            raise ValueError(
                "Selected customer index not found."
            )

        customer = transformed_df.loc[
            [customer_index]
        ]

        customer_shap = explainer(
            customer.to_numpy(),
            max_evals=evaluation_count
        )

        individual_explanation = pd.DataFrame({
            "Feature": feature_names,
            "Feature Value": customer.iloc[0].values,
            "SHAP Value": customer_shap.values[0]
        })

        individual_explanation["Impact"] = (
            individual_explanation["SHAP Value"].apply(
                lambda value: (
                    "Increases churn risk"
                    if value > 0
                    else "Decreases churn risk"
                    if value < 0
                    else "No impact"
                )
            )
        )

        individual_explanation["Absolute Impact"] = (
            individual_explanation["SHAP Value"].abs()
        )

        individual_explanation = (
            individual_explanation.sort_values(
                by="Absolute Impact",
                ascending=False
            ).reset_index(drop=True)
        )

    return {
        "global_importance": importance_df,
        "individual_explanation": individual_explanation
    }
