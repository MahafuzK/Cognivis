
import os
import shutil
import tempfile
import logging

import numpy as np
import pandas as pd

from datetime import date, datetime
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from src.ingestion.pipeline import run_ingestion
from backend.services.dataset_store import dataset_store

router = APIRouter(
    prefix="/api/ingestion",
    tags=["Data Ingestion"]
)


def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, pd.DataFrame):
        return make_json_safe(value.to_dict(orient="records"))

    if isinstance(value, pd.Series):
        return make_json_safe(value.to_dict())

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    return str(value)


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):

    allowed_extensions = {".csv", ".xlsx", ".xls"}
    extension = os.path.splitext(file.filename or "")[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and Excel files are supported."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name

        result = run_ingestion(temp_path)

        original_df = result["dataframe"]
        cleaned_df = result["cleaned_dataframe"]

        dataset_store.save_dataset(
            original_df=original_df,
            cleaned_df=cleaned_df,
            metadata={
                "file_name": result["file_name"],
                "industry": result["industry_result"]
            }
        )

        response = {
            "status": "success",
            "file_name": result["file_name"],
            "rows": len(original_df),
            "columns": len(original_df.columns),

            # Return both DataFrames for Streamlit.
            "dataframe": original_df,
            "cleaned_dataframe": cleaned_df,

            "industry": result["industry_result"],
            "profile": result["profile"],
            "classifications": result["classifications"],
            "cleaning_report": result["cleaning_report"],
            "correction_report": result["correction_report"],
            "eda_results": result["eda_results"],
            "business_insights": result["business_insights"],
            "industry_analytics": result["industry_analytics"],
            "review": result["review"]
        }

        return make_json_safe(response)

    except HTTPException:
        raise

    except Exception:
        logging.exception("Dataset ingestion failed")
        raise HTTPException(
            status_code=500,
            detail="Dataset processing failed. Check backend logs."
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
