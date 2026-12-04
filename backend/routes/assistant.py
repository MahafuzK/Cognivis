
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.assistant.assistant import CognivisAssistant
from backend.services.dataset_store import dataset_store

router = APIRouter(
    prefix="/api/assistant",
    tags=["AI Business Assistant"]
)


class AssistantRequest(BaseModel):
    question: str


def get_assistant(df):
    """
    Initialize the assistant or reuse it when
    the uploaded dataset has not changed.
    """

    if (
        not hasattr(get_assistant, "assistant")
        or not hasattr(get_assistant, "dataframe")
        or not get_assistant.dataframe.equals(df)
    ):

        get_assistant.assistant = CognivisAssistant(
            dataframe=df
        )

        get_assistant.dataframe = df.copy()

    return get_assistant.assistant


@router.post("/ask")
def ask_assistant(request: AssistantRequest):

    try:

        df = dataset_store.get_dataset()

        if df is None or df.empty:
            raise HTTPException(
                status_code=400,
                detail="No dataset has been uploaded yet."
            )

        assistant = get_assistant(df)

        result = assistant.ask(request.question)

        return {
            "status": result["status"],
            "question": result["question"],
            "answer": result["answer"],
            "plan": result.get("plan"),
            "execution_result": result.get("execution_result")
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logging.exception(
            "AI Assistant request failed"
        )

        raise HTTPException(
            status_code=500,
            detail="AI Assistant processing failed."
        )


@router.post("/reset")
def reset_assistant():

    try:

        if hasattr(get_assistant, "assistant"):
            del get_assistant.assistant

        if hasattr(get_assistant, "dataframe"):
            del get_assistant.dataframe

        return {
            "status": "success",
            "message": "Assistant conversation reset successfully."
        }

    except Exception:

        logging.exception(
            "AI Assistant reset failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to reset assistant conversation."
        )
