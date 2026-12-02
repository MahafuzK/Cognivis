
import pandas as pd

from src.ingestion.correction_engine import (
    apply_feedback_corrections
)

from src.ingestion.cleaner import clean_dataset


# --------------------------------------------------
# 1. CREATE SAMPLE DATASET
# --------------------------------------------------

df = pd.DataFrame({
    "customer_id": [101, 102, 103, 104],
    "last_recharge_date": [
        "2026-11-01",
        None,
        "2026-11-15",
        None
    ]
})


# --------------------------------------------------
# 2. CURRENT COLUMN CLASSIFICATIONS
# --------------------------------------------------

classifications = {
    "customer_id": {
        "category": "customer_id",
        "data_type": "int64"
    },
    "last_recharge_date": {
        "category": "usage",
        "data_type": "object"
    }
}


# --------------------------------------------------
# 3. SIMULATE NLP-GENERATED INSTRUCTIONS
# --------------------------------------------------

instructions = {
    "issues": [
        {
            "column": "last_recharge_date",
            "issue_type": "classification",
            "requested_action": "recategorize",
            "target_category": "date",
            "missing_strategy": "not_specified",
            "explanation": "This is a date column."
        },
        {
            "column": "last_recharge_date",
            "issue_type": "missing_values",
            "requested_action": "change_missing_strategy",
            "target_category": "date",
            "missing_strategy": "preserve_missing",
            "explanation": "Preserve missing dates."
        }
    ]
}


# --------------------------------------------------
# 4. APPLY CORRECTION ENGINE
# --------------------------------------------------

corrections = apply_feedback_corrections(
    df=df,
    classifications=classifications,
    instructions=instructions
)

corrected_classifications = corrections[
    "corrected_classifications"
]

cleaning_overrides = corrections[
    "cleaning_overrides"
]


# --------------------------------------------------
# 5. APPLY CLEANING OVERRIDES
# --------------------------------------------------

cleaned_df, report = clean_dataset(
    df,
    cleaning_overrides=cleaning_overrides
)


# --------------------------------------------------
# 6. VERIFY RESULTS
# --------------------------------------------------

print("\nCORRECTION REPORT")
print("-----------------")

for correction in corrections["correction_report"]:
    print(correction)

print("\nUPDATED CLASSIFICATION")
print("----------------------")

print(
    corrected_classifications["last_recharge_date"]["category"]
)

print("\nCLEANING OVERRIDES")
print("------------------")

print(cleaning_overrides)

print("\nMISSING VALUES BEFORE:", df["last_recharge_date"].isna().sum())

print(
    "MISSING VALUES AFTER:",
    cleaned_df["last_recharge_date"].isna().sum()
)

# Assertions: fail the test if corrections are incorrect
assert (
    corrected_classifications["last_recharge_date"]["category"]
    == "date"
)

assert (
    cleaned_df["last_recharge_date"].isna().sum() == 2
)

print("\nAll correction engine tests passed!")
