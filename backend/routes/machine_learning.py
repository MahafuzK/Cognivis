
import logging
import numpy as np
import pandas as pd

from datetime import date, datetime
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.ml.engine import run_classification, SUPPORTED_MODELS
from backend.services.dataset_store import dataset_store
from backend.services.model_store import model_store


router = APIRouter(
    prefix="/api/ml",
    tags=["Machine Learning"]
)


class TrainingRequest(BaseModel):
    target_column: str

    model_names: list[str] = Field(
        default_factory=lambda: SUPPORTED_MODELS.copy()
    )

    exclude_columns: list[str] = Field(
        default_factory=list
    )


def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, pd.DataFrame):
        return make_json_safe(
            value.to_dict(orient="records")
        )

    if isinstance(value, pd.Series):
        return make_json_safe(value.to_dict())

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()

    if value is None or isinstance(value, (str, int, float, bool)):

        if isinstance(value, float) and not np.isfinite(value):
            return None

        return value

    return str(value)


@router.post("/train")
def train_models(request: TrainingRequest):

    try:
        # Get the currently uploaded dataset
        df = dataset_store.get_dataset()

        # Train selected machine learning models
        results = run_classification(
            df=df,
            target_column=request.target_column,
            model_names=request.model_names,
            exclude_columns=request.exclude_columns
        )

        # Store actual trained model objects in backend memory
        # These will be used later by the SHAP Explainability API
        model_store.save_models(results)

        model_summaries = {}

        for model_name, model_result in results["models"].items():

            customer_predictions = (
                model_result["customer_predictions"]
                .head(100)
            )

            prediction_records = customer_predictions.to_dict(
                orient="records"
            )

            model_summaries[model_name] = {

                "metrics": model_result["metrics"],

                "cross_validation": model_result[
                    "cross_validation"
                ],

                "training_records": model_result[
                    "training_records"
                ],

                "testing_records": model_result[
                    "testing_records"
                ],

                "scoring_records": model_result[
                    "scoring_records"
                ],

                # Support both existing frontend formats
                "customer_predictions": prediction_records,

                "predictions": prediction_records
            }

        return make_json_safe({

            "status": "success",

            "target_column": results["target_column"],

            "features": results["features"],

            "total_records": results["total_records"],

            "models": model_summaries

        })

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logging.exception(
            "ML model training failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Model training failed. Check backend logs."
        )
