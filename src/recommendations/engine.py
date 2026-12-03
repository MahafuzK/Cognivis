
"""
Business Recommendation Engine for Cognivis.

Converts customer-level SHAP explanations into
actionable, evidence-based business recommendations.
"""

from src.recommendations.rules import RECOMMENDATION_RULES


def normalize_feature_name(feature):
    """Normalize feature names for rule matching."""

    return str(feature).lower().replace(" ", "_")


def is_increasing_risk(impact):
    """Check whether a SHAP impact increases churn risk."""

    impact = str(impact).lower()

    return (
        "increase" in impact
        or "positive" in impact
    )


def generate_recommendations(
    customer_data,
    individual_explanation,
    risk_category
):
    """
    Generate recommendations using customer data and SHAP.

    Parameters:
        customer_data: Customer's original data (Series or dict).
        individual_explanation: SHAP explanation DataFrame.
        risk_category: High, Medium or Low.

    Returns:
        List of business recommendations.
    """

    if individual_explanation is None or individual_explanation.empty:
        return []

    recommendations = []
    matched_categories = set()

    available_columns = set(customer_data.index) if hasattr(
        customer_data, "index"
    ) else set(customer_data.keys())

    for _, row in individual_explanation.iterrows():

        feature = str(row["Feature"])
        normalized_feature = normalize_feature_name(feature)

        # Only consider features that increase churn risk
        if not is_increasing_risk(row["Impact"]):
            continue

        # Match SHAP feature against business rules
        for rule in RECOMMENDATION_RULES:

            matched = any(
                keyword in normalized_feature
                for keyword in rule["keywords"]
            )

            if not matched:
                continue

            # Avoid duplicate recommendation categories
            if rule["category"] in matched_categories:
                continue

            # Avoid recommendations for unavailable columns
            original_feature = feature.split("__")[-1]

            if (
                original_feature not in available_columns
                and feature not in available_columns
            ):
                continue

            priority = rule["priority"]

            # Elevate medium-priority actions for high-risk customers
            if risk_category == "High" and priority == "Medium":
                priority = "High"

            recommendations.append({
                "category": rule["category"],
                "recommendation": rule["action"],
                "priority": priority,
                "triggering_feature": feature,
                "feature_value": row["Feature Value"],
                "shap_value": float(row["SHAP Value"])
            })

            matched_categories.add(rule["category"])

    # Sort recommendations by priority
    priority_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    recommendations.sort(
        key=lambda item: priority_order.get(
            item["priority"], 3
        )
    )

    return recommendations
