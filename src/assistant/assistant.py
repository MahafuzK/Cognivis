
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
        "general_question",
        "unsupported"
    }

    MAX_HISTORY_MESSAGES = 12

    # --------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------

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

    # --------------------------------------------------
    # CAPABILITY DETECTION
    # --------------------------------------------------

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

    # --------------------------------------------------
    # QUESTION VALIDATION
    # --------------------------------------------------

    def _validate_question(self, question):

        if not isinstance(question, str):
            raise ValueError(
                "Question must be text."
            )

        question = question.strip()

        if not question:
            raise ValueError(
                "Please enter a valid question."
            )

        if len(question) > 2000:
            raise ValueError(
                "Question is too long. Please keep it under 2000 characters."
            )

        return question

    # --------------------------------------------------
    # CONVERSATION HISTORY
    # --------------------------------------------------

    def _save_conversation(
        self,
        question,
        answer
    ):

        self.conversation_history.extend([
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": answer
            }
        ])

        self.conversation_history = (
            self.conversation_history[
                -self.MAX_HISTORY_MESSAGES:
            ]
        )

    # --------------------------------------------------
    # MAIN ASSISTANT WORKFLOW
    # --------------------------------------------------

    def ask(self, question):

        try:

            question = self._validate_question(question)

            # ------------------------------------------
            # 1. UNDERSTAND QUESTION WITH CONTEXT
            # ------------------------------------------

            analytical_plan = (
                self.intent_interpreter.interpret_question(
                    question=question,
                    available_columns=self.available_columns,
                    available_ml_results=self.available_ml_results,
                    conversation_history=self.conversation_history
                )
            )

            # ------------------------------------------
            # 2. VALIDATE AI PLAN
            # ------------------------------------------

            if not isinstance(analytical_plan, dict):
                raise ValueError(
                    "AI returned an invalid analytical plan."
                )

            intent = analytical_plan.get("intent")

            if intent not in self.SUPPORTED_INTENTS:
                raise ValueError(
                    "AI returned an unsupported intent."
                )

            # ------------------------------------------
            # 3. HANDLE UNSUPPORTED QUESTIONS
            # ------------------------------------------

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

            # ------------------------------------------
            # 4. EXECUTE PYTHON ANALYSIS
            # ------------------------------------------

            execution_result = self.query_engine.execute(
                analytical_plan
            )

            # ------------------------------------------
            # 5. GENERATE BUSINESS EXPLANATION
            # ------------------------------------------

            answer = self.response_generator.generate_response(
                question=question,
                analytical_plan=analytical_plan,
                execution_result=execution_result,
                conversation_history=self.conversation_history
            )

            # ------------------------------------------
            # 6. SAVE CONVERSATION
            # ------------------------------------------

            self._save_conversation(
                question,
                answer
            )

            # ------------------------------------------
            # 7. RETURN COMPLETE RESPONSE
            # ------------------------------------------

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

    # --------------------------------------------------
    # RESET CONVERSATION
    # --------------------------------------------------

    def reset_conversation(self):

        self.conversation_history = []
