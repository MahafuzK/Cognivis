
import pandas as pd

from src.ml.preprocessor import prepare_features


df = pd.DataFrame({
    "age": [25, 30, None, 40, 35],
    "monthly_bill": [299, 499, 399, None, 599],
    "contract_type": ["monthly", "yearly", "monthly", "yearly", "monthly"],
    "city": ["Mumbai", "Delhi", "Mumbai", "Pune", "Delhi"],
    "churn": [0, 1, 0, 1, 0]
})

X, y, preprocessor = prepare_features(df, "churn")

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Numeric columns:", X.select_dtypes(include="number").columns.tolist())
print("Categorical columns:", X.select_dtypes(include="object").columns.tolist())

print("\nPreprocessor created successfully!")
