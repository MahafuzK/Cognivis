
import logging
import numpy as np
import pandas as pd

from datetime import date, datetime
from fastapi import APIRouter, HTTPException

from src.analysis.eda import analyze_dataset
from backend.services.dataset_store import dataset_store

router = APIRouter(
    prefix="/api/analytics",
    tags=["Analytics"]
)


def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, pd.DataFrame):
        return make_json_safe(value.to_dict(orient="records"))

    if isinstance(value, pd.Series):
        return make_json_safe(value.to_dict())

    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()

    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    return str(value)


@router.post("/analyze")
def analyze_data():

    try:
        df = dataset_store.get_dataset()

        results = analyze_dataset(df)

        return make_json_safe({
            "status": "success",
            "analytics": results
        })

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:
        logging.exception("Analytics execution failed")

        raise HTTPException(
            status_code=500,
            detail="Analytics processing failed."
        )
