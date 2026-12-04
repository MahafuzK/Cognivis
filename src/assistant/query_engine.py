
import pandas as pd
import numpy as np


class QueryEngine:

    MAX_RESULT_ROWS = 100
    MAX_QUERY_LIMIT = 1000

    ALLOWED_AGGREGATIONS = {
        "mean", "sum", "count", "median", "min", "max"
    }

    ALLOWED_FILTER_OPERATORS = {
        "equals",
        "not_equals",
        "greater_than",
        "less_than",
        "greater_equal",
        "less_equal",
        "contains",
        "in"
    }

    ALLOWED_CHART_TYPES = {
        "bar", "line", "area"
    }

    # --------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------

    def __init__(
        self,
        dataframe,
        ml_results=None,
        segmentation_results=None
    ):

        if not isinstance(dataframe, pd.DataFrame):
            raise ValueError("A valid pandas DataFrame is required.")

        if dataframe.empty:
            raise ValueError("The dataset is empty.")

        self.df = dataframe.copy()

        self.ml_results = ml_results
        self.segmentation_results = segmentation_results
        self.previous_execution_result = None

        self.operations = {
            "descriptive_statistics": self.descriptive_statistics,
            "grouped_analysis": self.grouped_analysis,
            "filtering": self.filtering,
            "sorting": self.sorting,
            "correlation": self.correlation,
            "distribution": self.distribution,
            "churn_analysis": self.churn_analysis,
            "customer_lookup": self.customer_lookup,
            "segmentation_analysis": self.segmentation_analysis,
            "ml_prediction_analysis": self.ml_prediction_analysis,
            "follow_up_calculation": self.follow_up_calculation,
            "general_question": self.general_question
        }

    # --------------------------------------------------
    # VALIDATION HELPERS
    # --------------------------------------------------

    def validate_columns(self, columns):

        if not isinstance(columns, list):
            raise ValueError("Columns must be provided as a list.")

        invalid_columns = [
            col for col in columns
            if not isinstance(col, str)
            or col not in self.df.columns
        ]

        if invalid_columns:
            raise ValueError(
                f"Unknown dataset columns: {invalid_columns}"
            )

    def validate_limit(self, limit):

        if limit is None:
            return

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
            or limit > self.MAX_QUERY_LIMIT
        ):
            raise ValueError(
                f"Limit must be between 1 and {self.MAX_QUERY_LIMIT}."
            )

    def validate_plan(self, plan):

        if not isinstance(plan, dict):
            raise ValueError("Invalid analytical plan.")

        intent = plan.get("intent")

        if intent not in self.operations:
            raise ValueError(
                f"Unsupported analytical operation: {intent}"
            )

        # Validate selected columns
        columns = plan.get("columns") or []

        self.validate_columns(columns)

        # Validate grouping column
        group_by = plan.get("group_by")

        if group_by is not None:
            self.validate_columns([group_by])

        # Validate metric column
        metric = plan.get("metric")

        if metric is not None:
            self.validate_columns([metric])

        # Validate sorting column
        sort_by = plan.get("sort_by")

        if sort_by is not None:
            self.validate_columns([sort_by])

        # Validate filters
        filters = plan.get("filters") or []

        if not isinstance(filters, list):
            raise ValueError("Filters must be provided as a list.")

        for condition in filters:

            if not isinstance(condition, dict):
                raise ValueError("Each filter must be an object.")

            column = condition.get("column")
            operator = condition.get("operator")

            self.validate_columns([column])

            if operator not in self.ALLOWED_FILTER_OPERATORS:
                raise ValueError(
                    f"Unsupported filter operator: {operator}"
                )

            if "value" not in condition:
                raise ValueError(
                    f"Missing value for filter on '{column}'."
                )

            value = condition["value"]

            if isinstance(value, (dict, tuple, set)):
                raise ValueError(
                    "Filter values must be simple values or lists."
                )

            if operator == "in" and not isinstance(value, list):
                raise ValueError(
                    "The 'in' filter requires a list."
                )

            if operator != "in" and isinstance(value, list):
                raise ValueError(
                    "List values are only supported with the 'in' operator."
                )

        # Validate sorting order
        sort_order = plan.get("sort_order")

        if sort_order is not None:
            if sort_order not in ["ascending", "descending"]:
                raise ValueError("Invalid sorting order.")

        self.validate_limit(plan.get("limit"))

        # Validate aggregation
        aggregation = plan.get("aggregation")

        if aggregation is not None:
            if aggregation not in self.ALLOWED_AGGREGATIONS:
                raise ValueError("Unsupported aggregation.")

        # Validate chart type
        chart_type = plan.get("chart_type")

        if chart_type is not None:
            if chart_type not in self.ALLOWED_CHART_TYPES:
                raise ValueError("Unsupported chart type.")

    # --------------------------------------------------
    # RESULT HELPERS
    # --------------------------------------------------

    def prepare_records(self, dataframe, limit=None):

        if limit is not None:
            dataframe = dataframe.head(limit)

        records = dataframe.to_dict("records")

        cleaned_records = []

        for record in records:

            cleaned_record = {}

            for key, value in record.items():

                if isinstance(value, np.generic):
                    value = value.item()

                if isinstance(value, pd.Timestamp):
                    value = value.isoformat()

                if value is None or pd.isna(value):
                    value = None

                cleaned_record[key] = value

            cleaned_records.append(cleaned_record)

        return cleaned_records

    def create_table_result(
        self,
        title,
        dataframe,
        total_records=None
    ):

        if total_records is None:
            total_records = len(dataframe)

        return {
            "type": "table",
            "title": title,
            "data": self.prepare_records(
                dataframe,
                self.MAX_RESULT_ROWS
            ),
            "total_records": total_records,
            "returned_records": min(
                total_records,
                self.MAX_RESULT_ROWS
            )
        }

    # --------------------------------------------------
    # MAIN EXECUTION
    # --------------------------------------------------

    def execute(self, plan):

        self.validate_plan(plan)

        intent = plan["intent"]

        if intent == "follow_up_calculation":
            if self.previous_execution_result is None:
                raise ValueError(
                    "No previous analysis result is available for this follow-up."
                )

            result = self.operations[intent](plan)
        else:
            result = self.operations[intent](plan)

        self.previous_execution_result = result
        return result

    # --------------------------------------------------
    # 1. DESCRIPTIVE STATISTICS
    # --------------------------------------------------

    def descriptive_statistics(self, plan):

        columns = plan.get("columns") or []

        if not columns:
            columns = self.df.select_dtypes(
                include=np.number
            ).columns.tolist()

        if not columns:
            raise ValueError(
                "No numerical columns available."
            )

        non_numeric = [
            col for col in columns
            if not pd.api.types.is_numeric_dtype(self.df[col])
        ]

        if non_numeric:
            raise ValueError(
                f"Descriptive statistics require numerical columns. "
                f"Invalid columns: {non_numeric}"
            )

        result = self.df[columns].describe().round(2)

        result = result.reset_index()

        return {
            "type": "table",
            "title": "Descriptive Statistics",
            "data": self.prepare_records(result)
        }

    # --------------------------------------------------
    # 2. GROUPED ANALYSIS
    # --------------------------------------------------

    def grouped_analysis(self, plan):

        group_by = plan.get("group_by")
        metric = plan.get("metric")

        aggregation = plan.get("aggregation") or "mean"

        if not group_by:
            raise ValueError(
                "A grouping column is required."
            )

        if metric:

            if aggregation != "count" and not pd.api.types.is_numeric_dtype(
                self.df[metric]
            ):
                raise ValueError(
                    f"Aggregation '{aggregation}' requires "
                    f"a numerical metric column."
                )

            result = (
                self.df.groupby(group_by, dropna=False)[metric]
                .agg(aggregation)
                .reset_index()
            )

        else:

            if aggregation != "count":
                raise ValueError(
                    "A metric column is required for this aggregation."
                )

            result = (
                self.df.groupby(group_by, dropna=False)
                .size()
                .reset_index(name="count")
            )

        return self.create_table_result(
            f"{aggregation.title()} of {metric or 'records'} by {group_by}",
            result
        )

    # --------------------------------------------------
    # FILTER VALUE CONVERSION
    # --------------------------------------------------

    def convert_filter_value(self, column, value):

        series = self.df[column]

        if pd.api.types.is_numeric_dtype(series):

            try:
                return float(value)
            except (ValueError, TypeError):
                raise ValueError(
                    f"Filter value for '{column}' must be numerical."
                )

        if pd.api.types.is_datetime64_any_dtype(series):

            try:
                return pd.to_datetime(value)
            except (ValueError, TypeError):
                raise ValueError(
                    f"Invalid date value for '{column}'."
                )

        return value

    # --------------------------------------------------
    # 3. FILTERING
    # --------------------------------------------------

    def filtering(self, plan):

        filters = plan.get("filters") or []

        if not filters:
            raise ValueError(
                "At least one filter condition is required."
            )

        result = self.df.copy()

        for condition in filters:

            column = condition["column"]
            operator = condition["operator"]
            value = condition["value"]

            series = result[column]

            # Handle missing values explicitly
            if operator == "equals" and pd.isna(value):
                result = result[series.isna()]
                continue

            if operator == "not_equals" and pd.isna(value):
                result = result[series.notna()]
                continue

            if operator == "contains":

                result = result[
                    series.astype("string").str.contains(
                        str(value),
                        case=False,
                        regex=False,
                        na=False
                    )
                ]

                continue

            if operator == "in":

                converted_values = [
                    self.convert_filter_value(column, item)
                    for item in value
                ]

                result = result[
                    series.isin(converted_values)
                ]

                continue

            value = self.convert_filter_value(column, value)

            if operator == "equals":
                result = result[series == value]

            elif operator == "not_equals":
                result = result[series != value]

            elif operator in [
                "greater_than",
                "less_than",
                "greater_equal",
                "less_equal"
            ]:

                if not (
                    pd.api.types.is_numeric_dtype(series)
                    or pd.api.types.is_datetime64_any_dtype(series)
                ):
                    raise ValueError(
                        f"Comparison operator '{operator}' "
                        f"requires a numerical or date column."
                    )

                if operator == "greater_than":
                    result = result[series > value]

                elif operator == "less_than":
                    result = result[series < value]

                elif operator == "greater_equal":
                    result = result[series >= value]

                elif operator == "less_equal":
                    result = result[series <= value]

        return self.create_table_result(
            "Filtered Records",
            result,
            total_records=len(result)
        )

    # --------------------------------------------------
    # 4. SORTING
    # --------------------------------------------------

    def sorting(self, plan):

        sort_by = plan.get("sort_by")

        sort_order = plan.get("sort_order") or "descending"

        limit = plan.get("limit")

        if not sort_by:
            raise ValueError(
                "A sorting column is required."
            )

        result = self.df.sort_values(
            by=sort_by,
            ascending=(sort_order == "ascending"),
            na_position="last"
        )

        total_records = len(result)

        if limit:
            result = result.head(limit)

        return self.create_table_result(
            f"Records sorted by {sort_by}",
            result,
            total_records=(
                min(total_records, limit)
                if limit else total_records
            )
        )

    # --------------------------------------------------
    # 5. CORRELATION
    # --------------------------------------------------

    def correlation(self, plan):

        columns = plan.get("columns") or []

        if not columns:
            columns = self.df.select_dtypes(
                include=np.number
            ).columns.tolist()

        numeric_data = self.df[columns].select_dtypes(
            include=np.number
        )

        if numeric_data.shape[1] < 2:
            raise ValueError(
                "At least two numerical columns are required "
                "for correlation analysis."
            )

        result = numeric_data.corr().round(3)

        return {
            "type": "matrix",
            "title": "Correlation Analysis",
            "data": result.to_dict()
        }

    # --------------------------------------------------
    # 6. DISTRIBUTION
    # --------------------------------------------------

    def distribution(self, plan):

        columns = plan.get("columns") or []

        if not columns:
            raise ValueError(
                "Please specify a column for distribution analysis."
            )

        column = columns[0]

        result = (
            self.df[column]
            .value_counts(dropna=False)
            .head(50)
            .reset_index()
        )

        result.columns = [column, "count"]

        return {
            "type": "chart",
            "title": f"Distribution of {column}",
            "chart_type": plan.get("chart_type") or "bar",
            "data": self.prepare_records(result)
        }

    # --------------------------------------------------
    # 7. CHURN ANALYSIS
    # --------------------------------------------------

    def churn_analysis(self, plan):

        churn_column = next(
            (
                col for col in self.df.columns
                if col.lower() in [
                    "churn",
                    "churn_status",
                    "is_churned",
                    "churned"
                ]
            ),
            None
        )

        if churn_column is None:

            churn_column = next(
                (
                    col for col in self.df.columns
                    if "churn" in col.lower()
                ),
                None
            )

        if churn_column is None:
            raise ValueError(
                "No churn column found in the dataset."
            )

        result = (
            self.df[churn_column]
            .value_counts(dropna=False)
            .reset_index()
        )

        result.columns = [
            "churn_status",
            "customer_count"
        ]

        total = len(self.df)

        result["percentage"] = (
            result["customer_count"] / total
        ) * 100

        result["percentage"] = result["percentage"].round(2)

        return {
            "type": "table",
            "title": "Churn Analysis",
            "data": self.prepare_records(result)
        }

    # --------------------------------------------------
    # 8. CUSTOMER LOOKUP
    # --------------------------------------------------

    def customer_lookup(self, plan):

        filters = plan.get("filters") or []

        if not filters:
            raise ValueError(
                "Customer lookup requires at least one filter."
            )

        return self.filtering(plan)

    # --------------------------------------------------
    # 9. SEGMENTATION ANALYSIS
    # --------------------------------------------------

    def segmentation_analysis(self, plan):

        if self.segmentation_results is None:
            raise ValueError(
                "Customer segmentation results are not available."
            )

        segmented_results = self.segmentation_results

        # Support the actual Cognivis session-state structure
        if isinstance(segmented_results, dict):

            if "results" in segmented_results:
                segmented_results = segmented_results["results"]

            if isinstance(segmented_results, dict):
                segmented_df = segmented_results.get(
                    "segmented_data"
                )
            else:
                segmented_df = segmented_results

        else:
            segmented_df = segmented_results

        if not isinstance(segmented_df, pd.DataFrame):
            raise ValueError(
                "No valid segmented customer DataFrame found."
            )

        if "cluster" not in segmented_df.columns:
            raise ValueError(
                "Cluster assignments are missing."
            )

        result = (
            segmented_df["cluster"]
            .value_counts(dropna=False)
            .sort_index()
            .reset_index()
        )

        result.columns = [
            "cluster",
            "customer_count"
        ]

        return {
            "type": "table",
            "title": "Customer Segment Distribution",
            "data": self.prepare_records(result)
        }

    # --------------------------------------------------
    # 10. ML PREDICTION ANALYSIS
    # --------------------------------------------------

    def ml_prediction_analysis(self, plan):

        if not isinstance(self.ml_results, dict):
            raise ValueError(
                "Machine learning results are not available."
            )

        models = self.ml_results.get("models", {})

        if not isinstance(models, dict) or not models:
            raise ValueError(
                "No trained model results found."
            )

        model_name = (
            plan.get("model_name")
            or plan.get("ml_task")
        )

        if model_name and model_name in models:
            selected_model = models[model_name]

        elif model_name:
            raise ValueError(
                f"Model '{model_name}' is not available."
            )

        else:
            selected_model = next(iter(models.values()))

        if not isinstance(selected_model, dict):
            raise ValueError(
                "Invalid model result structure."
            )

        predictions = selected_model.get(
            "customer_predictions"
        )

        if not isinstance(predictions, pd.DataFrame):
            raise ValueError(
                "Customer predictions are unavailable."
            )

        if "risk_category" not in predictions.columns:
            raise ValueError(
                "Risk category information is missing "
                "from customer predictions."
            )

        risk_counts = (
            predictions["risk_category"]
            .value_counts(dropna=False)
            .reset_index()
        )

        risk_counts.columns = [
            "risk_category",
            "customer_count"
        ]

        return {
            "type": "table",
            "title": "Customer Risk Distribution",
            "data": self.prepare_records(risk_counts)
        }


    # --------------------------------------------------
    # FOLLOW-UP CALCULATION
    # --------------------------------------------------

    @staticmethod
    def _group_values_match(actual, expected):
        """Compare group labels while handling numeric JSON values."""
        if actual == expected:
            return True

        try:
            return float(actual) == float(expected)
        except (TypeError, ValueError):
            return str(actual).strip().lower() == str(expected).strip().lower()

    def follow_up_calculation(self, plan):

        previous = self.previous_execution_result

        if not isinstance(previous, dict):
            raise ValueError("The previous analysis result is unavailable.")

        if previous.get("type") != "table":
            raise ValueError(
                "The previous analysis did not produce a table for comparison."
            )

        records = previous.get("data")
        if not isinstance(records, list) or not records:
            raise ValueError("The previous analysis contains no result rows.")

        group_by = plan["group_by"]
        metric = plan["metric"]
        baseline_group = plan["baseline_group"]
        comparison_group = plan["comparison_group"]

        baseline_value = None
        comparison_value = None

        for record in records:
            if not isinstance(record, dict):
                continue

            if group_by not in record or metric not in record:
                continue

            try:
                value = float(record[metric])
            except (TypeError, ValueError):
                continue

            if self._group_values_match(record[group_by], baseline_group):
                baseline_value = value

            if self._group_values_match(record[group_by], comparison_group):
                comparison_value = value

        if baseline_value is None or comparison_value is None:
            raise ValueError(
                "The previous result does not contain both requested groups "
                "and the requested metric. Run the grouped analysis again."
            )

        if baseline_value == 0:
            raise ValueError(
                "Percentage difference cannot be calculated because "
                "the baseline value is zero."
            )

        percentage_difference = (
            (baseline_value - comparison_value) / abs(baseline_value)
        ) * 100

        result = {
            "type": "calculation",
            "title": "Percentage Difference",
            "data": {
                "metric": metric,
                "group_by": group_by,
                "baseline_group": baseline_group,
                "baseline_value": round(baseline_value, 2),
                "comparison_group": comparison_group,
                "comparison_value": round(comparison_value, 2),
                "percentage_difference": round(percentage_difference, 2),
                "interpretation": (
                    "The comparison group is lower than the baseline."
                    if percentage_difference >= 0
                    else "The comparison group is higher than the baseline."
                )
            }
        }

        return result

    # --------------------------------------------------
    # 11. GENERAL QUESTION
    # --------------------------------------------------

    def general_question(self, plan):

        explanation = plan.get("explanation", "")

        return {
            "type": "text",
            "title": "General Business Question",
            "data": explanation
        }
