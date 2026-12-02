
import re

COLUMN_CATEGORIES = {
    "customer_id": [
        "customer_id", "client_id", "user_id", "account_id"
    ],
    "name": [
        "name"
    ],
    "contact": [
        "email", "phone", "mobile", "contact"
    ],
    "revenue": [
        "revenue", "sales", "income"
    ],
    "billing": [
        "bill", "billing", "payment", "invoice",
        "charges", "price", "amount"
    ],
    "usage": [
        "usage", "data_used", "consumption",
        "recharge_frequency", "minutes_used",
        "recharge"
    ],
    "tenure": [
        "tenure", "subscription_length", "customer_age_months"
    ],
    "complaints": [
        "complaint", "issue", "support_ticket",
        "service_request"
    ],
    "churn": [
        "churn", "churned", "attrition",
        "cancelled", "canceled"
    ],
    "date": [
        "date", "time", "timestamp", "created_at"
    ],
    "location": [
        "city", "state", "country", "address", "location"
    ],
    "demographics": [
        "age", "gender", "occupation", "income_group"
    ]
}


def normalize_column_name(column):
    return re.sub(
        r"[^a-z0-9]+", "_", str(column).lower()
    ).strip("_")


def classify_columns(df):
    results = {}

    for column in df.columns:
        normalized = normalize_column_name(column)

        category = "unknown"

        for label, keywords in COLUMN_CATEGORIES.items():
            if any(keyword in normalized for keyword in keywords):
                category = label
                break

        results[column] = {
            "normalized_name": normalized,
            "category": category,
            "data_type": str(df[column].dtype),
            "confidence": (
                "rule_based" if category != "unknown"
                else "unclassified"
            )
        }

    return results
