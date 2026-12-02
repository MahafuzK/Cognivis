
import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

n = 100

df = pd.DataFrame({
    "customer_id": range(1001, 1001 + n),
    "customer_name": [f"Customer_{i}" for i in range(1, n + 1)],
    "age": np.random.randint(18, 65, n),
    "city": np.random.choice(
        ["Mumbai", "Delhi", "Pune", "Bangalore", "Chennai"], n
    ),
    "gender": np.random.choice(["Male", "Female"], n),
    "tenure": np.random.randint(1, 60, n),
    "monthly_bill": np.random.choice([199, 299, 399, 499, 599], n),
    "data_usage_gb": np.round(np.random.uniform(1, 100, n), 2),
    "recharge_frequency": np.random.randint(1, 10, n),
    "complaint_count": np.random.randint(0, 6, n),
    "payment_method": np.random.choice(
        ["UPI", "Card", "Cash", "Net Banking"], n
    ),
    "churn": np.random.choice([0, 1], n, p=[0.75, 0.25]),
    "last_recharge_date": pd.date_range(
        "2026-01-01", periods=n, freq="D"
    )
})

# Introduce missing values
df.loc[[5, 15, 25], "monthly_bill"] = np.nan
df.loc[[10, 20], "city"] = np.nan
df.loc[[30, 40], "data_usage_gb"] = np.nan

# Add unfamiliar column first
df["customer_segment_code"] = np.random.choice(
    ["A", "B", "C"], len(df)
)

# Introduce two exact duplicate records
df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

# Save dataset
output_path = Path("data/raw/telecom_customers.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"Dataset created: {output_path}")
print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")
