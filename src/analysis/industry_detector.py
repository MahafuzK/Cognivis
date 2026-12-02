
INDUSTRY_KEYWORDS = {
    "telecom": [
        "recharge", "data_usage", "monthly_bill",
        "network", "sim", "call_duration",
        "tenure", "plan"
    ],

    "automotive": [
        "vehicle", "car_model", "service_date",
        "vehicle_price", "mileage", "dealer",
        "test_drive"
    ],

    "ecommerce": [
        "product", "order", "quantity",
        "cart", "shipping", "returns",
        "purchase_date", "order_value"
    ],

    "banking": [
        "account_balance", "transaction",
        "account_type", "loan", "credit_score",
        "interest_rate", "branch"
    ],

    "retail": [
        "store", "inventory", "stock",
        "product_category", "sales",
        "store_location", "unit_price"
    ],

    "saas": [
        "subscription", "monthly_recurring_revenue",
        "plan_type", "login_count",
        "feature_usage", "renewal_date",
        "cancellation"
    ]
}


def detect_industry(columns):
    """
    Predict the industry using dataset column names.
    """

    normalized_columns = [
        str(column).lower().replace(" ", "_")
        for column in columns
    ]

    scores = {}

    for industry, keywords in INDUSTRY_KEYWORDS.items():

        matched_keywords = [
            keyword
            for keyword in keywords
            if any(
                keyword in column
                for column in normalized_columns
            )
        ]

        scores[industry] = {
            "score": len(matched_keywords),
            "matched_keywords": matched_keywords
        }

    # Find the industry with the highest score
    best_industry = max(
        scores,
        key=lambda industry: scores[industry]["score"]
    )

    best_score = scores[best_industry]["score"]

    # Avoid making predictions without sufficient evidence
    if best_score < 2:
        return {
            "industry": "unknown",
            "confidence": 0,
            "scores": scores
        }

    # Calculate a simple confidence score
    total_keywords = len(
        INDUSTRY_KEYWORDS[best_industry]
    )

    confidence = round(
        (best_score / total_keywords) * 100, 2
    )

    return {
        "industry": best_industry,
        "confidence": confidence,
        "scores": scores
    }
