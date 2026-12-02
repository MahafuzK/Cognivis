
from src.ingestion.loader import load_dataset
from src.ingestion.cleaner import clean_dataset

df = load_dataset("data/raw/telecom_customers.csv")

cleaned_df, report = clean_dataset(df)

print("RAW RECORDS:", len(df))
print("CLEANED RECORDS:", len(cleaned_df))
print("DUPLICATES REMOVED:", report["duplicates_removed"])

print("\nCHURN DISTRIBUTION AFTER CLEANING:")
print(cleaned_df["churn"].value_counts())

print("\nMISSING VALUES:")
print(cleaned_df.isnull().sum())
