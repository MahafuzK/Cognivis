
from pathlib import Path

from src.ingestion.loader import load_dataset
from src.ingestion.profiler import profile_dataset
from src.ingestion.classifier import classify_columns
from src.ingestion.cleaner import clean_dataset
from src.ingestion.review import generate_review

from src.ingestion.correction_engine import (
    apply_feedback_corrections
)

from src.analysis.eda import analyze_dataset
from src.analysis.insights import generate_insights
from src.analysis.industry_detector import detect_industry
from src.analysis.industry_analytics import generate_industry_analytics


def run_ingestion(file_path, correction_instructions=None):

    # 1. Load original dataset
    df = load_dataset(file_path)

    # 2. Generate original dataset profile
    profile = profile_dataset(df)

    # 3. Classify columns
    classifications = classify_columns(df)

    # 4. Prepare correction settings
    cleaning_overrides = {}
    correction_report = []

    if correction_instructions is not None:

        corrections = apply_feedback_corrections(
            df=df,
            classifications=classifications,
            instructions=correction_instructions
        )

        classifications = corrections[
            "corrected_classifications"
        ]

        cleaning_overrides = corrections[
            "cleaning_overrides"
        ]

        correction_report = corrections[
            "correction_report"
        ]

    # 5. Clean dataset using approved strategies
    cleaned_df, cleaning_report = clean_dataset(
        df,
        cleaning_overrides=cleaning_overrides
    )

    # 6. Perform exploratory data analysis
    eda_results = analyze_dataset(cleaned_df)

    # 7. Generate business insights
    business_insights = generate_insights(cleaned_df)

    # 8. Detect industry
    industry_result = detect_industry(cleaned_df.columns)

    # 9. Generate industry-specific KPIs
    industry_analytics = generate_industry_analytics(
        cleaned_df,
        industry_result["industry"]
    )

    # 10. Generate review information
    review = generate_review(
        df,
        cleaned_df,
        cleaning_report,
        classifications
    )

    return {
        "file_name": Path(file_path).name,
        "dataframe": df,
        "profile": profile,
        "classifications": classifications,
        "cleaned_dataframe": cleaned_df,
        "cleaning_report": cleaning_report,
        "correction_report": correction_report,
        "eda_results": eda_results,
        "business_insights": business_insights,
        "industry_result": industry_result,
        "industry_analytics": industry_analytics,
        "review": review
    }
