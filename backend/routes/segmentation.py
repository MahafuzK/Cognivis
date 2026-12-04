
import logging
import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.segmentation.engine import run_segmentation
from src.segmentation.profiler import generate_cluster_profiles
from backend.services.dataset_store import dataset_store


router = APIRouter(
    prefix="/api/segmentation",
    tags=["Customer Segmentation"]
)


class SegmentationRequest(BaseModel):
    n_clusters: int | None = Field(default=None, ge=2)
    exclude_columns: list[str] = Field(default_factory=list)


def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]

    if isinstance(value, pd.DataFrame):
        return make_json_safe(value.to_dict(orient="records"))

    if isinstance(value, pd.Series):
        return make_json_safe(value.to_dict())

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


@router.post("/run")
def segment_customers(request: SegmentationRequest):

    try:
        df = dataset_store.get_dataset()

        if df is None or df.empty:
            raise ValueError(
                "No approved dataset available. Upload a dataset first."
            )

        # Run segmentation
        results = run_segmentation(
            df=df,
            n_clusters=request.n_clusters,
            exclude_columns=request.exclude_columns
        )

        segmented_df = results["segmented_data"]

        # Generate cluster profiles
        profiles = generate_cluster_profiles(
            segmented_df=segmented_df,
            feature_columns=results["feature_columns"]
        )

        response = {
            "status": "success",
            "total_records": len(segmented_df),

            "optimal_clusters": results["optimal_clusters"],
            "selected_clusters": results["selected_clusters"],
            "feature_columns": results["feature_columns"],
            "silhouette_score": results["silhouette_score"],
            "inertia": results["inertia"],

            "evaluation_results": results["evaluation_results"],

            "segmented_data": segmented_df.to_dict(
                orient="records"
            ),

            "profiles": profiles
        }

        return make_json_safe(response)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:
        logging.exception("Customer segmentation failed")

        raise HTTPException(
            status_code=500,
            detail="Segmentation failed. Check backend logs."
        )
