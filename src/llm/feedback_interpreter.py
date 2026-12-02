
import os
import json

from dotenv import load_dotenv
from openai import OpenAI


# Load API key and model configuration from .env
load_dotenv()

MODEL_NAME = os.getenv(
    "OPENAI_MODEL",
    "gpt-4.1-mini"
)


# Categories currently supported by ChurnIQ
ALLOWED_CATEGORIES = [
    "customer_id",
    "name",
    "contact",
    "revenue",
    "billing",
    "usage",
    "tenure",
    "complaints",
    "churn",
    "date",
    "location",
    "demographics",
    "other"
]


def interpret_rejection_feedback(
    rejection_reason,
    available_columns,
    current_classifications
):
    """
    Interpret user rejection feedback and return
    structured data correction instructions.

    This function does not modify the dataset.
    """

    if not rejection_reason.strip():
        raise ValueError("Rejection feedback cannot be empty.")

    if not available_columns:
        raise ValueError("No dataset columns were provided.")

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. "
            "Please configure it in your .env file."
        )

    client = OpenAI(api_key=api_key)

    # Information provided to the NLP model
    context = {
        "user_feedback": rejection_reason,
        "available_columns": available_columns,
        "current_classifications": current_classifications,
        "allowed_categories": ALLOWED_CATEGORIES
    }

    instructions = """
    You are the feedback interpretation engine of ChurnIQ,
    an intelligent business data platform.

    Your task is to understand why a user rejected a dataset
    and convert their feedback into structured correction
    instructions.

    Rules:

    1. Only refer to columns present in available_columns.
    2. Never invent column names.
    3. Only use categories from allowed_categories.
    4. Identify incorrect column classifications.
    5. Identify missing-value handling complaints.
    6. Identify requests to exclude irrelevant columns.
    7. Identify data type and duplicate-related complaints.
    8. Do not assume the user's intentions if unclear.
    9. If feedback is vague, request clarification.
    10. Never generate Python code or SQL queries.
    11. Never claim that a correction has already happened.
    12. Only extract actions explicitly requested or clearly
        implied by the user's feedback.

    Supported issue types:
    classification, missing_values, duplicates,
    outliers, data_type, irrelevant_column, other.

    Supported actions:
    recategorize, change_missing_strategy,
    exclude_column, review_only, unknown.

    Supported missing-value strategies:
    preserve_missing, median, mean, mode,
    drop_rows, not_specified.

    Return only the requested structured output.
    """

    response = client.responses.create(
        model=MODEL_NAME,
        instructions=instructions,
        input=json.dumps(context),
        text={
            "format": {
                "type": "json_schema",
                "name": "churniq_feedback",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "string"
                        },
                        "requires_clarification": {
                            "type": "boolean"
                        },
                        "clarification_question": {
                            "type": "string"
                        },
                        "issues": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {
                                        "type": "string"
                                    },
                                    "issue_type": {
                                        "type": "string",
                                        "enum": [
                                            "classification",
                                            "missing_values",
                                            "duplicates",
                                            "outliers",
                                            "data_type",
                                            "irrelevant_column",
                                            "other"
                                        ]
                                    },
                                    "requested_action": {
                                        "type": "string",
                                        "enum": [
                                            "recategorize",
                                            "change_missing_strategy",
                                            "exclude_column",
                                            "review_only",
                                            "unknown"
                                        ]
                                    },
                                    "target_category": {
                                        "type": "string",
                                        "enum": ALLOWED_CATEGORIES
                                    },
                                    "missing_strategy": {
                                        "type": "string",
                                        "enum": [
                                            "preserve_missing",
                                            "median",
                                            "mean",
                                            "mode",
                                            "drop_rows",
                                            "not_specified"
                                        ]
                                    },
                                    "explanation": {
                                        "type": "string"
                                    }
                                },
                                "required": [
                                    "column",
                                    "issue_type",
                                    "requested_action",
                                    "target_category",
                                    "missing_strategy",
                                    "explanation"
                                ],
                                "additionalProperties": False
                            }
                        }
                    },
                    "required": [
                        "summary",
                        "requires_clarification",
                        "clarification_question",
                        "issues"
                    ],
                    "additionalProperties": False
                }
            }
        }
    )

    if not response.output_text:
        raise ValueError(
            "The NLP model returned an empty response."
        )

    result = json.loads(response.output_text)

    # Validate that every referenced column exists
    valid_columns = {
        column.lower(): column
        for column in available_columns
    }

    for issue in result["issues"]:

        column = issue["column"]

        if column and column.lower() in valid_columns:

            # Preserve the exact original column name
            issue["column"] = valid_columns[column.lower()]

        else:

            # Do not allow invented or unknown column names
            issue["column"] = None
            issue["requested_action"] = "unknown"

    return result
