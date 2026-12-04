
import os
import json

from openai import OpenAI


class IntentInterpreter:

    SUPPORTED_INTENTS = {
        "descriptive_statistics",
        "grouped_analysis",
        "filtering",
        "sorting",
        "correlation",
        "distribution",
        "churn_analysis",
        "customer_lookup",
        "segmentation_analysis",
        "ml_prediction_analysis",
        "follow_up_calculation",
        "general_question",
        "unsupported"
    }

    ALLOWED_AGGREGATIONS = {
        "mean", "sum", "count", "median", "min", "max"
    }

    ALLOWED_FILTER_OPERATORS = {
        "equals", "not_equals", "greater_than",
        "less_than", "greater_equal", "less_equal",
        "contains", "in"
    }

    ALLOWED_CHART_TYPES = {
        "bar", "line", "area"
    }

    ALLOWED_CALCULATIONS = {
        "percentage_difference"
    }

    MAX_LIMIT = 1000

    # --------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------

    def __init__(self):

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing.")

        self.client = OpenAI(
            api_key=api_key,
            timeout=30.0,
            max_retries=1
        )

        self.model = os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        )

    # --------------------------------------------------
    # SYSTEM PROMPT
    # --------------------------------------------------

    def build_system_prompt(self):

        return """
You are the intent interpreter for Cognivis,
an intelligent cross-industry business analytics platform.

Your job is to convert the user's latest question
into a structured JSON analytical plan.

ARCHITECTURE:
1. You understand the user's question.
2. You generate a structured analytical plan.
3. Python executes the analysis.
4. Another AI component explains Python's results.

You must NOT calculate results.
You must NOT generate Python or SQL.
You must NOT invent columns, values or models.

CONVERSATION AWARENESS:

You will receive recent conversation history.
Previous assistant messages may contain actual Python
execution results.

Use those results when interpreting follow-up questions.

Examples:

Previous question:
"Show churn rates by city."

Follow-up:
"Which city has the highest rate?"

Interpret the follow-up using the previous analysis.

Previous question:
"Show the top 10 customers by monthly bill."

Follow-up:
"Show only the top 5."

Interpret the follow-up as sorting by monthly bill
in descending order with a limit of 5.

FOLLOW-UP CALCULATIONS:

Use follow_up_calculation when the user asks for a
calculation using values from a previous analytical result.

Currently supported calculation:
- percentage_difference

For percentage_difference:
- calculation_type = "percentage_difference"
- metric = the numerical metric being compared
- group_by = the grouping column
- baseline_group = the baseline group's actual value
- comparison_group = the comparison group's actual value

Example:

Previous result:
Mean monthly_bill grouped by churn:
churn = 0: 415.22
churn = 1: 379.77

Follow-up:
"What is the percentage difference between these two groups?"

Generate a plan with:
- intent = "follow_up_calculation"
- calculation_type = "percentage_difference"
- metric = "monthly_bill"
- group_by = "churn"
- baseline_group = 0
- comparison_group = 1

The baseline is the reference value.
The comparison group is compared against the baseline.

Do NOT calculate the percentage.
Python will perform the calculation.

Important:
- Only use values supported by previous execution results.
- Never invent missing group values.
- If the previous result does not contain the required
  values, use unsupported.
- Do not use this intent for unrelated questions.

GENERAL CONVERSATION RULES:

- Resolve references such as "that city", "those customers",
  "highest one", and "show me more" using recent context.
- Preserve previous analytical context only when relevant.
- A new unrelated question starts a new analysis.
- Never assume previous results are still valid if the
  latest question changes the requested analysis.
- If the follow-up is ambiguous, use unsupported rather
  than inventing missing context.
- Only use columns available in the current dataset.

SUPPORTED INTENTS:

- descriptive_statistics
- grouped_analysis
- filtering
- sorting
- correlation
- distribution
- churn_analysis
- customer_lookup
- segmentation_analysis
- ml_prediction_analysis
- follow_up_calculation
- general_question
- unsupported

RETURN EXACTLY THIS JSON STRUCTURE:

{
    "intent": "operation_name",
    "columns": [],
    "group_by": null,
    "metric": null,
    "aggregation": null,
    "filters": [],
    "sort_by": null,
    "sort_order": null,
    "limit": null,
    "chart_type": null,
    "requires_ml": false,
    "ml_task": null,
    "calculation_type": null,
    "baseline_group": null,
    "comparison_group": null,
    "explanation": "Short explanation"
}

GENERAL RULES:
- Only use exact available column names.
- Never invent columns or model names.
- Use null for inapplicable fields.
- Use empty lists for unused list fields.
- If the request cannot be answered, use unsupported.

DESCRIPTIVE STATISTICS:
Use descriptive_statistics for averages, minimum,
maximum, standard deviation and numerical summaries.

GROUPED ANALYSIS:
Use grouped_analysis for metrics grouped by categories.
Specify group_by, metric and aggregation.
Allowed aggregations: mean, sum, count, median, min, max.

FILTERING:
Use filtering for records matching conditions.
Every filter must contain column, operator and value.
Allowed operators: equals, not_equals, greater_than,
less_than, greater_equal, less_equal, contains, in.

SORTING:
Use sorting for ordering or ranking records.
Specify sort_by and sort_order.
sort_order must be ascending or descending.

CORRELATION:
Use correlation for relationships between numerical columns.
Correlation does not establish causation.

DISTRIBUTION:
Use distribution for frequency analysis.
Specify an available column.
Allowed chart types: bar, line, area.

CHURN:
Use churn_analysis only if a churn-related column exists.

SEGMENTATION:
Use segmentation_analysis only if customer segmentation
results are available.

MACHINE LEARNING:
Use ml_prediction_analysis only if trained ML results
are available.
Set requires_ml to true.
Use only an available model name in ml_task.

GENERAL QUESTIONS:
Use general_question for general concepts that do not
require calculations on the uploaded dataset.

Return only valid JSON.
"""

    # --------------------------------------------------
    # CONTEXT
    # --------------------------------------------------

    def build_context(
        self,
        available_columns,
        available_ml_results=None
    ):

        if not isinstance(available_columns, list):
            raise ValueError(
                "Available columns must be provided as a list."
            )

        if not all(
            isinstance(column, str)
            for column in available_columns
        ):
            raise ValueError(
                "Dataset column names must be strings."
            )

        return {
            "available_columns": available_columns,
            "available_ml_results": available_ml_results or []
        }

    # --------------------------------------------------
    # CONVERSATION HISTORY
    # --------------------------------------------------

    def prepare_history(self, conversation_history):

        if not conversation_history:
            return []

        messages = []

        for message in conversation_history[-6:]:

            if not isinstance(message, dict):
                continue

            role = message.get("role")
            content = message.get("content")

            if role not in ["user", "assistant"]:
                continue

            if not isinstance(content, str) or not content.strip():
                continue

            messages.append({
                "role": role,
                "content": content[:3000]
            })

        return messages

    # --------------------------------------------------
    # PLAN NORMALIZATION
    # --------------------------------------------------

    def normalize_plan(self, plan):

        defaults = {
            "intent": "unsupported",
            "columns": [],
            "group_by": None,
            "metric": None,
            "aggregation": None,
            "filters": [],
            "sort_by": None,
            "sort_order": None,
            "limit": None,
            "chart_type": None,
            "requires_ml": False,
            "ml_task": None,
            "calculation_type": None,
            "baseline_group": None,
            "comparison_group": None,
            "explanation": ""
        }

        normalized = defaults.copy()

        normalized.update({
            key: value
            for key, value in plan.items()
            if key in defaults
        })

        return normalized

    # --------------------------------------------------
    # PLAN VALIDATION
    # --------------------------------------------------

    def validate_plan(
        self,
        plan,
        available_columns,
        available_ml_results=None
    ):

        if not isinstance(plan, dict):
            raise ValueError(
                "AI returned an invalid analytical plan."
            )

        plan = self.normalize_plan(plan)

        intent = plan["intent"]

        if intent not in self.SUPPORTED_INTENTS:
            raise ValueError(
                f"Unsupported intent: {intent}"
            )

        columns = plan["columns"]

        if not isinstance(columns, list):
            raise ValueError(
                "Columns must be provided as a list."
            )

        invalid_columns = [
            col for col in columns
            if not isinstance(col, str)
            or col not in available_columns
        ]

        if invalid_columns:
            raise ValueError(
                f"Unavailable columns: {invalid_columns}"
            )

        for field in ["group_by", "metric", "sort_by"]:

            column = plan[field]

            if column is not None:

                if (
                    not isinstance(column, str)
                    or column not in available_columns
                ):
                    raise ValueError(
                        f"Invalid column in {field}: {column}"
                    )

        filters = plan["filters"]

        if not isinstance(filters, list):
            raise ValueError(
                "Filters must be a list."
            )

        for condition in filters:

            if not isinstance(condition, dict):
                raise ValueError(
                    "Each filter must be an object."
                )

            column = condition.get("column")
            operator = condition.get("operator")

            if column not in available_columns:
                raise ValueError(
                    f"Invalid filter column: {column}"
                )

            if operator not in self.ALLOWED_FILTER_OPERATORS:
                raise ValueError(
                    f"Invalid filter operator: {operator}"
                )

            if "value" not in condition:
                raise ValueError(
                    f"Missing filter value for {column}."
                )

            value = condition["value"]

            if isinstance(value, (dict, tuple, set)):
                raise ValueError(
                    "Invalid filter value."
                )

            if operator == "in" and not isinstance(value, list):
                raise ValueError(
                    "The 'in' operator requires a list."
                )

            if operator != "in" and isinstance(value, list):
                raise ValueError(
                    "List values are only allowed with 'in'."
                )

        aggregation = plan["aggregation"]

        if aggregation is not None:
            if aggregation not in self.ALLOWED_AGGREGATIONS:
                raise ValueError(
                    f"Invalid aggregation: {aggregation}"
                )

        sort_order = plan["sort_order"]

        if sort_order is not None:
            if sort_order not in ["ascending", "descending"]:
                raise ValueError(
                    "Invalid sorting order."
                )

        limit = plan["limit"]

        if limit is not None:

            if (
                not isinstance(limit, int)
                or isinstance(limit, bool)
                or limit < 1
                or limit > self.MAX_LIMIT
            ):
                raise ValueError(
                    "Invalid result limit."
                )

        chart_type = plan["chart_type"]

        if chart_type is not None:
            if chart_type not in self.ALLOWED_CHART_TYPES:
                raise ValueError(
                    f"Invalid chart type: {chart_type}"
                )

        if intent == "grouped_analysis" and not plan["group_by"]:
            raise ValueError(
                "Grouped analysis requires a grouping column."
            )

        if intent in ["filtering", "customer_lookup"] and not filters:
            raise ValueError(
                "This operation requires at least one filter."
            )

        if intent == "sorting" and not plan["sort_by"]:
            raise ValueError(
                "Sorting requires a column."
            )

        if intent == "distribution" and not columns:
            raise ValueError(
                "Distribution requires a column."
            )

        if intent == "churn_analysis":

            if not any(
                "churn" in col.lower()
                for col in available_columns
            ):
                raise ValueError(
                    "No churn-related column is available."
                )

        # FOLLOW-UP CALCULATION VALIDATION

        if intent == "follow_up_calculation":

            if plan["calculation_type"] not in self.ALLOWED_CALCULATIONS:
                raise ValueError(
                    "Unsupported follow-up calculation."
                )

            if not plan["metric"] or not plan["group_by"]:
                raise ValueError(
                    "Follow-up calculation requires a metric "
                    "and grouping column."
                )

            if plan["baseline_group"] is None:
                raise ValueError(
                    "A baseline group is required."
                )

            if plan["comparison_group"] is None:
                raise ValueError(
                    "A comparison group is required."
                )

        capabilities = available_ml_results or []

        if intent == "segmentation_analysis":

            if "customer_segmentation" not in capabilities:
                raise ValueError(
                    "Segmentation results are unavailable."
                )

        if intent == "ml_prediction_analysis":

            model_names = [
                name for name in capabilities
                if name != "customer_segmentation"
            ]

            if not model_names:
                raise ValueError(
                    "No ML models are available."
                )

            plan["requires_ml"] = True

            ml_task = plan["ml_task"]

            if ml_task is not None and ml_task not in model_names:
                raise ValueError(
                    f"Unavailable ML model: {ml_task}"
                )

        return plan

    # --------------------------------------------------
    # MAIN INTERPRETATION
    # --------------------------------------------------

    def interpret_question(
        self,
        question,
        available_columns,
        available_ml_results=None,
        conversation_history=None
    ):

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "Please enter a valid question."
            )

        context = self.build_context(
            available_columns,
            available_ml_results
        )

        messages = [
            {
                "role": "system",
                "content": self.build_system_prompt()
            }
        ]

        messages.extend(
            self.prepare_history(conversation_history)
        )

        messages.append({
            "role": "user",
            "content": (
                "AVAILABLE DATASET AND ML CONTEXT:\n\n"
                + json.dumps(context, indent=2)
                + "\n\nLATEST USER QUESTION:\n\n"
                + question
                + "\n\nGenerate the analytical plan for the latest question."
            )
        })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError(
                "AI returned an empty analytical plan."
            )

        try:
            result = json.loads(content)

        except json.JSONDecodeError as error:
            raise ValueError(
                "AI returned invalid JSON."
            ) from error

        return self.validate_plan(
            plan=result,
            available_columns=available_columns,
            available_ml_results=available_ml_results
        )
