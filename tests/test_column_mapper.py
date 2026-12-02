
import pandas as pd

from src.ingestion.column_mapper import map_dataset_columns


df = pd.DataFrame({
    "customer_id": [101, 102, 103],
    "bill_amount": [299, 499, 599],
    "data_consumption": [2.5, 5.0, 7.2],
    "customer_tenure": [12, 24, 36],
    "last_recharge_date": [
        "2026-11-01",
        "2026-11-02",
        "2026-11-03"
    ],
    "mystery_code": [10, 20, 30]
})

mappings = map_dataset_columns(df)

print("\nDYNAMIC COLUMN MAPPING RESULTS")
print("--------------------------------")

for column, details in mappings.items():
    print(
        f"{column:25} -> "
        f"{details['category']:15} "
        f"({details['confidence']})"
    )

assert mappings["bill_amount"]["category"] == "billing"
assert mappings["data_consumption"]["category"] == "usage"
assert mappings["customer_tenure"]["category"] == "tenure"
assert mappings["last_recharge_date"]["category"] == "date"

print("\nAll column mapping tests passed!")
