
import re
import pandas as pd


# --------------------------------------------------
# 1. BUSINESS COLUMN CATEGORIES AND THEIR SYNONYMS
# --------------------------------------------------

COLUMN_SYNONYMS = {

    "customer_id": [
        "customer_id",
        "client_id",
        "user_id",
        "subscriber_id",
        "account_id"
    ],

    "name": [
        "customer_name",
        "client_name",
        "user_name",
        "full_name",
        "name"
    ],

    "contact": [
        "phone",
        "phone_number",
        "mobile",
        "email",
        "email_address"
    ],

    "revenue": [
        "revenue",
        "sales",
        "total_revenue",
        "monthly_revenue",
        "total_sales",
        "income"
    ],

    "billing": [
        "monthly_bill",
        "bill_amount",
        "invoice_total",
        "billing_amount",
        "subscription_fee",
        "payment_amount"
    ],

    "usage": [
        "data_usage",
        "data_usage_gb",
        "data_consumption",
        "usage_amount",
        "recharge_frequency",
        "call_duration",
        "login_count",
        "usage_frequency"
    ],

    "tenure": [
        "tenure",
        "customer_tenure",
        "subscription_months",
        "membership_duration",
        "customer_age_months"
    ],

    "complaints": [
        "complaint_count",
        "complaints",
        "support_tickets",
        "service_requests",
        "ticket_count"
    ],

    "churn": [
        "churn",
        "churn_status",
        "churned",
        "customer_left",
        "attrition",
        "attrition_flag"
    ],

    "date": [
        "date",
        "last_recharge_date",
        "signup_date",
        "registration_date",
        "purchase_date",
        "transaction_date",
        "service_date",
        "renewal_date",
        "cancellation_date"
    ],

    "location": [
        "city",
        "state",
        "country",
        "region",
        "address",
        "postal_code",
        "zip_code"
    ],

    "demographics": [
        "age",
        "gender",
        "occupation",
        "marital_status",
        "income_group"
    ]
}


# --------------------------------------------------
# 2. NORMALIZE COLUMN NAMES
# --------------------------------------------------

def normalize_column_name(column):

    column = str(column).strip().lower()

    column = re.sub(
        r"[^a-z0-9]+",
        "_",
        column
    )

    return column.strip("_")


# --------------------------------------------------
# 3. MAP A SINGLE COLUMN
# --------------------------------------------------

def map_single_column(column, series):

    normalized = normalize_column_name(column)

    # First: exact synonym matching
    for category, synonyms in COLUMN_SYNONYMS.items():

        normalized_synonyms = [
            normalize_column_name(name)
            for name in synonyms
        ]

        if normalized in normalized_synonyms:

            return {
                "original_column": column,
                "normalized_column": normalized,
                "category": category,
                "confidence": "high",
                "method": "exact_synonym"
            }

    # Second: date data-type detection
    date_keywords = [
        "date",
        "timestamp",
        "datetime"
    ]

    if any(
        keyword in normalized
        for keyword in date_keywords
    ):

        return {
            "original_column": column,
            "normalized_column": normalized,
            "category": "date",
            "confidence": "medium",
            "method": "date_keyword"
        }

    # Third: numeric data-type awareness
    if pd.api.types.is_numeric_dtype(series):

        return {
            "original_column": column,
            "normalized_column": normalized,
            "category": "other",
            "confidence": "low",
            "method": "numeric_type_only"
        }

    # Fourth: unknown columns
    return {
        "original_column": column,
        "normalized_column": normalized,
        "category": "other",
        "confidence": "low",
        "method": "unclassified"
    }


# --------------------------------------------------
# 4. MAP ALL DATASET COLUMNS
# --------------------------------------------------

def map_dataset_columns(df):

    mappings = {}

    for column in df.columns:

        mappings[column] = map_single_column(
            column,
            df[column]
        )

    return mappings
