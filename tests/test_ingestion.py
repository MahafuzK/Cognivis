
from src.ingestion.pipeline import run_ingestion

result = run_ingestion("data/raw/telecom_customers.csv")

print("\n===== RAW DATA =====")
print("Rows:", len(result["dataframe"]))

print("\n===== CLEANING REPORT =====")
print(result["cleaning_report"])

print("\n===== CLEANED DATA =====")
print("Rows:", len(result["cleaned_dataframe"]))
print("Columns:", len(result["cleaned_dataframe"].columns))

print("\n===== CLASSIFICATION =====")
for column, details in result["classifications"].items():
    print(f"{column} -> {details['category']}")

print("\nChurnIQ ingestion and cleaning completed!")
