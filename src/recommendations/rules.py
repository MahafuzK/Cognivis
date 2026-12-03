
"""
Business recommendation rules for Cognivis.

These rules connect model explanations to actionable
business recommendations.
"""

RECOMMENDATION_RULES = [

    {
        "keywords": [
            "complaint",
            "support_ticket",
            "service_issue"
        ],
        "action": (
            "Investigate and resolve the customer's "
            "outstanding complaints or service issues."
        ),
        "category": "Customer Experience",
        "priority": "High"
    },

    {
        "keywords": [
            "usage",
            "activity",
            "engagement",
            "recharge_frequency",
            "visits"
        ],
        "action": (
            "Review the customer's engagement patterns "
            "and consider a targeted re-engagement campaign."
        ),
        "category": "Customer Engagement",
        "priority": "Medium"
    },

    {
        "keywords": [
            "billing",
            "monthly_bill",
            "price",
            "payment",
            "cost"
        ],
        "action": (
            "Review the customer's billing or payment "
            "experience and check whether the current "
            "plan is suitable."
        ),
        "category": "Pricing and Billing",
        "priority": "Medium"
    },

    {
        "keywords": [
            "tenure",
            "customer_age",
            "subscription_duration"
        ],
        "action": (
            "Provide additional onboarding and relationship "
            "support to strengthen customer retention."
        ),
        "category": "Customer Retention",
        "priority": "Medium"
    },

    {
        "keywords": [
            "revenue",
            "total_spend",
            "purchase_value",
            "lifetime_value"
        ],
        "action": (
            "Review the customer's value and consider "
            "a suitable personalized retention strategy."
        ),
        "category": "Customer Value",
        "priority": "Medium"
    },

    {
        "keywords": [
            "renewal",
            "subscription"
        ],
        "action": (
            "Review the customer's renewal pattern "
            "and consider a timely follow-up before expiry."
        ),
        "category": "Renewal Management",
        "priority": "Medium"
    }

]
