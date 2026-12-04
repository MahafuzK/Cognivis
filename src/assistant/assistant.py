
import json
import logging

from src.assistant.intent_interpreter import IntentInterpreter
from src.assistant.query_engine import QueryEngine
from src.assistant.response_generator import ResponseGenerator


logger = logging.getLogger(__name__)


class CognivisAssistant:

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

    MAX_HISTORY_MESSAGES = 12

    def __init__(
        self,
        dataframe,
        ml_results=None,
        segmentation_results=None
    ):

        if dataframe is None or dataframe.empty:
            raise ValueError(
                "A valid analyzed dataset is required."
            )

        self.intent_interpreter = IntentInterpreter()

        self.query_engine = QueryEngine(
            dataframe=dataframe,
            ml_results=ml_results,
            segmentation_results=segmentation_results
        )

        self.response_generator = ResponseGenerator()
        self.conversation_history = []
        self.available_columns = dataframe.columns.tolist()

        self.available_ml_results = self._detect_capabilities(
            ml_results,
            segmentation_results
        )

    def _detect_capabilities(
        self,
        ml_results,
        segmentation_results
    ):

        capabilities = []

        if isinstance(ml_results, dict):

            models = ml_results.get("models", {})

            if isinstance(models, dict):

                for model_name, model_result in models.items():

                    if (
                        isinstance(model_result, dict)
                        and model_result.get("customer_predictions")
                        is not None
                    ):
                        capabilities.append(model_name)

        if segmentation_results is not None:

            segmented_results = segmentation_results

            if isinstance(segmented_results, dict):
                segmented_results = segmented_results.get(
                    "results",
                    segmented_results
                )

            if isinstance(segmented_results, dict):
                segmented_df = segmented_results.get(
                    "segmented_data"
                )
            else:
                segmented_df = segmented_results

            if (
                segmented_df is not None
                and hasattr(segmented_df, "columns")
                and "cluster" in segmented_df.columns
            ):
                capabilities.append("customer_segmentation")

        return capabilities

    def _validate_question(self, question):

        if not isinstance(question, str):
            raise ValueError("Question must be text.")

        question = question.strip()

        if not question:
            raise ValueError("Please enter a valid question.")

        if len(question) > 2000:
            raise ValueError(
                "Question is too long. Please keep it under 2000 characters."
            )

        return question

    def _save_conversation(
        self,
        question,
        answer,
        execution_result=None
    ):

        result_context = ""

        if execution_result is not None:
            try:
                result_json = json.dumps(
                    execution_result,
                    default=str
                )

                result_context = (
                    "\n\nPREVIOUS PYTHON EXECUTION RESULTS:\n"
                    + result_json[:1800]
                )

            except (TypeError, ValueError):
                result_context = (
                    "\n\nPREVIOUS PYTHON EXECUTION RESULTS "
                    "were unavailable for serialization."
                )

        assistant_context = answer + result_context

        self.conversation_history.extend([
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": assistant_context
            }
        ])

        self.conversation_history = (
            self.conversation_history[
                -self.MAX_HISTORY_MESSAGES:
            ]
        )

    def ask(self, question):

        try:

            question = self._validate_question(question)

            analytical_plan = (
                self.intent_interpreter.interpret_question(
                    question=question,
                    available_columns=self.available_columns,
                    available_ml_results=self.available_ml_results,
                    conversation_history=self.conversation_history
                )
            )

            if not isinstance(analytical_plan, dict):
                raise ValueError(
                    "AI returned an invalid analytical plan."
                )

            intent = analytical_plan.get("intent")

            if intent not in self.SUPPORTED_INTENTS:
                raise ValueError(
                    "AI returned an unsupported intent."
                )

            if intent == "unsupported":

                answer = (
                    "I couldn't identify a supported analysis "
                    "for your question using the available dataset "
                    "and capabilities. Please try asking about "
                    "available columns, business metrics, "
                    "customer behaviour or existing ML results."
                )

                self._save_conversation(
                    question,
                    answer
                )

                return {
                    "status": "unsupported",
                    "question": question,
                    "analytical_plan": analytical_plan,
                    "execution_result": None,
                    "answer": answer
                }

            execution_result = self.query_engine.execute(
                analytical_plan
            )

            answer = self.response_generator.generate_response(
                question=question,
                analytical_plan=analytical_plan,
                execution_result=execution_result,
                conversation_history=self.conversation_history
            )

            self._save_conversation(
                question,
                answer,
                execution_result
            )

            return {
                "status": "success",
                "question": question,
                "analytical_plan": analytical_plan,
                "execution_result": execution_result,
                "answer": answer
            }

        except Exception as error:

            logger.exception(
                "Cognivis Assistant request failed."
            )

            return {
                "status": "error",
                "question": question,
                "analytical_plan": None,
                "execution_result": None,
                "answer": (
                    "I couldn't complete this analysis. "
                    "Please try rephrasing your question."
                ),
                "error": str(error)
            }

    def reset_conversation(self):
        self.conversation_history = []
