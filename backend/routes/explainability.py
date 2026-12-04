
import logging
import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.dataset_store import dataset_store
from backend.services.model_store import model_store
from src.ml.explainer import generate_shap_explanations


router = APIRouter(
    prefix="/api/explainability",
    tags=["Explainability"]
)


class ExplainabilityRequest(BaseModel):
    model_name: str
    customer_index: int


def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, pd.DataFrame):
        return make_json_safe(
            value.to_dict(orient="records")
        )

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


@router.post("/generate")
def generate_explanation(request: ExplainabilityRequest):

    try:
        # Retrieve trained model
        model = model_store.get_model(request.model_name)

        if model is None:
            raise HTTPException(
                status_code=404,
                detail="Trained model not found. Please train models again."
            )

        # Retrieve cleaned dataset
        df = dataset_store.get_dataset()

        # Retrieve the features used during training
        features = model_store.features

        if not features:
            raise HTTPException(
                status_code=400,
                detail="Training feature information is unavailable."
            )

        missing_columns = [
            column for column in features
            if column not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing training features: {missing_columns}"
            )

        X = df[features].copy()

        if request.customer_index not in X.index:
            raise HTTPException(
                status_code=404,
                detail="Selected customer index was not found."
            )

        # Generate global and individual SHAP explanations
        results = generate_shap_explanations(
            model=model,
            X=X,
            customer_index=request.customer_index
        )

        return {
            "status": "success",
            "model_name": request.model_name,
            "customer_index": request.customer_index,
            "results": make_json_safe(results)
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logging.exception("SHAP explanation generation failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate SHAP explanation. Check backend logs."
        )
